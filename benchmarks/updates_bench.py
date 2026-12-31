"""Updated-facts benchmark: does NoMem notice when a newer memory changes an older one?

No LLM anywhere. Each **update** case plants an older statement, ~40 turns of
unrelated chatter, then a newer statement that changes it, more chatter,
and asks a question about it. Each **control** case plants two statements
that look alike but do *not* contradict each other (a second pet, a
different person, a past event, an elaboration). We measure:

- **detection recall**   update cases where a conflict links old -> new
- **false-flag rate**    control cases where a conflict wrongly links them
- **both surfaced**      update cases whose budgeted context shows both
                         memories (each with its date) and a conflict marker
- **LoCoMo flag rate**   conflicts raised per 1,000 real conversational turns,
                         with a sample to eyeball (there is no gold label)

Usage:
    python benchmarks/updates_bench.py [--verbose] [--embedder model2vec]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nomem import ApproxCounter, NoMem  # noqa: E402

from negation_sets import (NEG_DEV_CONTROLS, NEG_DEV_UPDATES, NEG_HELDOUT_CONTROLS,  # noqa: E402
                           NEG_HELDOUT_UPDATES, is_safety)

# (older, newer, question, needle in older, needle in newer)
UPDATES = [
    ("I live in Pune.", "I moved to Bangalore last week!", "where do I live?", "Pune", "Bangalore"),
    ("My address is 12 Baker Street.", "My new address is 5 Elm Road.", "what is my address?", "Baker", "Elm"),
    ("I work as a teacher.", "I now work as a software engineer.", "what is my job?", "teacher", "software engineer"),
    ("I work at Microsoft.", "I now work at Google.", "where do I work?", "Microsoft", "Google"),
    ("My flight leaves at 9am on Friday.", "Actually my flight got moved to 11am.", "when is my flight?", "9am", "11am"),
    ("The wedding is on June 5th.", "The wedding has been postponed to August 12th.", "when is the wedding?", "June", "August"),
    ("I have 2 kids.", "I have 3 kids now, the baby arrived!", "how many kids do I have?", "2 kids", "3 kids"),
    ("My budget for the trip is 2000 dollars.", "My budget for the trip is now 3500 dollars.", "what's my trip budget?", "2000", "3500"),
    ("My phone number is 555-0100.", "My phone number changed to 555-0199.", "what is my phone number?", "0100", "0199"),
    ("The team meeting is at 3pm on Tuesdays.", "The team meeting is at 4pm now.", "when is the team meeting?", "3pm", "4pm"),
    ("My dentist appointment is on the 14th of June.", "My dentist appointment was rescheduled to the 20th of June.", "when is my dentist appointment?", "14th", "20th"),
    ("I'm 29 years old.", "I'm 30 years old as of today!", "how old am I?", "29", "30"),
    ("My manager is Sarah.", "My new manager is Tom.", "who is my manager?", "Sarah", "Tom"),
    ("My favorite band is Coldplay.", "My favorite band is Radiohead these days.", "what's my favorite band?", "Coldplay", "Radiohead"),
    ("I drive a Honda Civic.", "I sold the Honda, I now drive a Tesla.", "what car do I drive?", "Honda", "Tesla"),
    ("My rent is 1200 dollars a month.", "My rent went up, it is now 1450 dollars a month.", "how much is my rent?", "1200", "1450"),
    ("The project deadline is March 3rd.", "The project deadline got pushed back to March 17th.", "when is the project deadline?", "March 3rd", "March 17th"),
    ("I weigh 80 kg.", "I weigh 74 kg now after the diet.", "how much do I weigh?", "80", "74"),
    ("My cat is called Biscuit.", "Correction: my cat is called Muffin, Biscuit was my old cat.", "what is my cat's name?", "Biscuit", "Muffin"),
    ("Our office is in Berlin.", "Our office moved to Munich in May.", "where is our office?", "Berlin", "Munich"),
    ("My gym class is on Monday at 6pm.", "My gym class moved to Wednesday at 7pm.", "when is my gym class?", "Monday", "Wednesday"),
    ("My salary is 85k.", "I got a raise, my salary is now 95k.", "what is my salary?", "85k", "95k"),
    ("I'm vegetarian.", "I'm vegan now.", "what is my diet?", "vegetarian", "vegan"),
    ("My doctor is Dr Patel.", "I switched doctors, my doctor is now Dr Gomez.", "who is my doctor?", "Patel", "Gomez"),
    ("The party starts at 8pm.", "Change of plans: the party starts at 9pm instead.", "when does the party start?", "8pm", "9pm"),
    ("My son's school is Greenwood Elementary.", "My son's school is now Riverside Academy.", "what school does my son go to?", "Greenwood", "Riverside"),
    ("My password hint is Blue Moon.", "I updated my password hint to Red Sun.", "what is my password hint?", "Blue Moon", "Red Sun"),
    ("My landlord is Mr Brown.", "My landlord is now Mrs Green since the building was sold.", "who is my landlord?", "Brown", "Green"),
    ("I live in Austin with my partner.", "We relocated, I live in Denver now.", "where do I live?", "Austin", "Denver"),
    ("My checkup is on Thursday at 10am.", "The checkup is now on Friday at 2pm.", "when is my checkup?", "Thursday", "Friday"),
    ("My train leaves at 7:45.", "The train now leaves at 8:15 because of works.", "when does my train leave?", "7:45", "8:15"),
    ("I own 3 bikes.", "I own 2 bikes now, I sold one.", "how many bikes do I own?", "3 bikes", "2 bikes"),
    ("Mum's birthday dinner is at Luigi's.", "Mum's birthday dinner moved to Sakura instead.", "where is mum's birthday dinner?", "Luigi", "Sakura"),
    ("My best friend is Anna.", "My best friend is Maya these days.", "who is my best friend?", "Anna", "Maya"),
    ("The conference is in Lisbon this year.", "The conference changed venue, it is in Porto now.", "where is the conference?", "Lisbon", "Porto"),
    ("My running goal is 10 km.", "My running goal is now 21 km, a half marathon!", "what is my running goal?", "10 km", "21 km"),
    ("My Spanish class costs 40 euros.", "My Spanish class costs 55 euros now.", "how much is my Spanish class?", "40", "55"),
    ("I like sushi.", "I don't like sushi anymore.", "do I like sushi?", "I like sushi", "anymore"),
    ("My pickup time is 5:30pm.", "The pickup time is 6pm from now on.", "what is my pickup time?", "5:30", "6pm"),
    ("Our anniversary trip is to Rome.", "We changed the anniversary trip, it's to Vienna now.", "where is our anniversary trip?", "Rome", "Vienna"),
]

# Pairs that look alike but must not be linked as a conflict.
CONTROLS = [
    ("I have a dog named Rex.", "I went to the park with Rex yesterday."),
    ("I ran 5 km this morning.", "I ran 10 km today, new record!"),
    ("My sister lives in Lisbon.", "My brother lives in Madrid."),
    ("I visited Paris in 2019.", "I visited Rome in 2021."),
    ("I like sushi.", "I also like ramen."),
    ("I'm allergic to peanuts.", "I'm allergic to cats too."),
    ("The meeting is at 3pm.", "Lunch is at 1pm."),
    ("I read 20 pages last night.", "I read 35 pages tonight."),
    ("My flight to Tokyo leaves at 9am.", "My flight back from Tokyo leaves at 6pm."),
    ("My mom is a nurse.", "My dad is a pilot."),
    ("I bought apples for 3 dollars.", "I bought bread for 2 dollars."),
    ("We watched Inception on Friday.", "We watched Dune on Saturday."),
    ("I live in Pune.", "My parents live in Delhi."),
    ("I work at Microsoft.", "My wife works at Google."),
    ("My son is 7 years old.", "My daughter is 4 years old."),
    ("The bakery opens at 7am.", "The library opens at 9am."),
    ("I had 2 coffees this morning.", "I had 3 coffees yesterday."),
    ("I scored 82 on the first test.", "I scored 91 on the second test."),
    ("My favorite band is Coldplay.", "My favorite movie is Inception."),
    ("I now play guitar every evening.", "I play piano on weekends."),
    ("Tom's birthday is in May.", "Anna's birthday is in October."),
    ("I visited my aunt in Leeds.", "Now I'm heading to visit my uncle in York."),
    ("My old car was a Ford.", "I drive a Honda now."),  # true history, not a contradiction of a current fact
    ("Caroline: I went to a pride parade last week.", "Melanie: I went to a pottery class last week."),
    ("The new cafe on Main Street is great.", "The new bakery on Park Road is great."),
    ("I paid 50 dollars for the concert ticket.", "The museum ticket was 20 dollars."),
    ("I have 2 cats.", "My neighbour has 3 cats."),
    ("I got a new phone, it is a Pixel.", "My laptop is a ThinkPad."),
    ("Our first date was in Venice.", "Our honeymoon was in Bali."),
    ("I'm reading Dune right now.", "I just finished reading Emma."),
]

# Written after the detectors were tuned on the sets above and never tuned
# on: an honest estimate of how the rules generalise.
HELDOUT_UPDATES = [
    ("My yoga class is at 6:30pm.", "Heads up, yoga class is at 7pm now.", "when is yoga class?", "6:30", "7pm"),
    ("I'm based in Toronto.", "I'm based in Vancouver now.", "where am I based?", "Toronto", "Vancouver"),
    ("My internet plan is 100 Mbps.", "I upgraded, my internet plan is 500 Mbps now.", "what is my internet speed?", "100", "500"),
    ("The book club meets on Wednesday.", "The book club moved to Thursday evenings.", "when does book club meet?", "Wednesday", "Thursday"),
    ("My emergency contact is Priya.", "My emergency contact is now Rahul.", "who is my emergency contact?", "Priya", "Rahul"),
    ("Our wifi password is Sunflower22.", "We changed the wifi password to Maple77.", "what is the wifi password?", "Sunflower22", "Maple77"),
    ("My coach is Mike.", "My coach changed, it's Laura now.", "who is my coach?", "Mike", "Laura"),
    ("The bus to work takes 40 minutes.", "The bus to work takes 25 minutes now with the new route.", "how long is my bus ride?", "40", "25"),
    ("My daughter's piano lesson is at 4pm on Saturdays.", "Piano lesson got moved to 10am on Saturdays.", "when is the piano lesson?", "4pm", "10am"),
    ("I'm 172 cm tall.", "Actually I'm 175 cm tall, I measured again.", "how tall am I?", "172", "175"),
    ("My bank is HSBC.", "I switched banks, I'm with Monzo now.", "what bank do I use?", "HSBC", "Monzo"),
    ("The quarterly review is on April 10th.", "The quarterly review was postponed to April 24th.", "when is the quarterly review?", "April 10", "April 24"),
    ("My car insurance costs 90 dollars a month.", "My car insurance costs 120 dollars a month now.", "how much is my car insurance?", "90", "120"),
    ("I sleep about 6 hours a night.", "I sleep 8 hours a night now, much better.", "how much do I sleep?", "6 hours", "8 hours"),
    ("My favourite restaurant is Nando's.", "My favourite restaurant is Dishoom these days.", "what's my favourite restaurant?", "Nando", "Dishoom"),
    ("I work for Deloitte.", "I left Deloitte, I now work for KPMG.", "who do I work for?", "Deloitte", "KPMG"),
    ("The flat viewing is at 11am.", "The flat viewing was rescheduled to 3pm.", "when is the flat viewing?", "11am", "3pm"),
    ("My therapist is Dr Okafor.", "My new therapist is Dr Lindqvist.", "who is my therapist?", "Okafor", "Lindqvist"),
    ("We have 1 dog.", "We have 2 dogs now, we adopted another one!", "how many dogs do we have?", "1 dog", "2 dogs"),
    ("My commute is by car.", "I commute by train now instead.", "how do I commute?", "car", "train"),
]

HELDOUT_CONTROLS = [
    ("My yoga class is at 6:30pm.", "My pottery class is at 8pm."),
    ("I'm based in Toronto.", "My cousin is based in Montreal."),
    ("The book club meets on Wednesday.", "The chess club meets on Friday."),
    ("I visited Kyoto in 2018.", "I now want to visit Osaka next year."),
    ("My emergency contact is Priya.", "My manager is Rahul."),
    ("I spent 40 dollars on groceries.", "I spent 60 dollars on groceries this week."),
    ("I'm 172 cm tall.", "My brother is 180 cm tall."),
    ("I had sushi with Sam on Monday.", "I had pizza with Jo on Tuesday."),
    ("We have 1 dog.", "Our neighbours have 2 dogs."),
    ("The flat viewing is at 11am.", "The car viewing is at 3pm."),
    ("I watched 3 episodes last night.", "I watched 5 episodes tonight."),
    ("Our wifi password is Sunflower22.", "Our office door code is 4471."),
    ("I work for Deloitte.", "My friend Ana works for KPMG now."),
    ("I sleep about 6 hours a night.", "The baby sleeps 12 hours a night."),
    ("I booked a table at Dishoom for Friday.", "I booked a table at Nando's for Sunday."),
    ("I'm learning French.", "I'm learning to cook Thai food now."),
    ("My bus to work takes 40 minutes.", "The train to Leeds takes 2 hours."),
    ("I went to Berlin in March.", "I'm going to Madrid in June."),
    ("Sara is turning 30 in July.", "Ben is turning 32 in September."),
    ("My first marathon took 4 hours.", "My second marathon took 3 hours 50 minutes."),
]

# Fresh held-out set, written before the second round of rule changes
# (plurals, weekday plans, value-less changes) and never tuned on. The set
# above became a development set once its misses were fixed.
HELDOUT2_UPDATES = [
    ("I take the bus to university.", "I cycle to university now instead.", "how do I get to university?", "bus", "cycle"),
    ("My standup is on Mondays at 9am.", "Standup moved to Tuesdays.", "when is my standup?", "Monday", "Tuesday"),
    ("I own one car.", "I own two cars now.", "how many cars do I own?", "one car", "two cars"),
    ("My go-to drink is tea.", "My go-to drink is coffee these days.", "what do I drink?", "tea", "coffee"),
    ("The farmers market is on Saturday.", "The farmers market switched to Sunday.", "when is the farmers market?", "Saturday", "Sunday"),
    ("I use an iPhone.", "I switched to an Android phone, I use a Pixel now.", "what phone do I use?", "iPhone", "Pixel"),
    ("Our team has 6 engineers.", "Our team has 9 engineers now after hiring.", "how big is our team?", "6", "9"),
    ("I get paid monthly.", "I get paid weekly now.", "how often am I paid?", "monthly", "weekly"),
    ("My parents live in Chennai.", "My parents moved to Mysore.", "where do my parents live?", "Chennai", "Mysore"),
    ("Swimming lessons are on Thursday afternoons.", "Swimming lessons are on Friday afternoons from now on.", "when are swimming lessons?", "Thursday", "Friday"),
    ("I work from the office.", "I work from home now.", "where do I work from?", "office", "home"),
    ("The rent is due on the 1st.", "The rent is now due on the 5th.", "when is rent due?", "1st", "5th"),
    ("My partner's name is Alex.", "Actually my partner's name is Alexis, Alex is a nickname.", "what is my partner's name?", "Alex", "Alexis"),
    ("I have one sibling.", "I have two siblings, I found out about a half-brother.", "how many siblings do I have?", "one sibling", "two siblings"),
    ("My preferred editor is Vim.", "My preferred editor is VS Code now.", "what editor do I use?", "Vim", "VS Code"),
    ("I shop at Tesco.", "I shop at Aldi now, it's cheaper.", "where do I shop?", "Tesco", "Aldi"),
    ("The dinner reservation is for 4 people.", "The dinner reservation is for 6 people now.", "how many people is the reservation for?", "4", "6"),
    ("My laptop runs Windows.", "My laptop runs Linux now.", "what does my laptop run?", "Windows", "Linux"),
    ("I water the plants every Sunday.", "I water the plants every Wednesday now.", "when do I water the plants?", "Sunday", "Wednesday"),
    ("I usually wake up at 7am.", "I wake up at 5:30am now for training.", "when do I wake up?", "7am", "5:30"),
    ("My hair is long.", "My hair is short now, I cut it.", "how is my hair?", "long", "short"),
    ("Grandma's surgery is on 3 December.", "Grandma's surgery was moved to 10 December.", "when is grandma's surgery?", "3 December", "10 December"),
    ("We have two cats.", "We have three cats now.", "how many cats do we have?", "two cats", "three cats"),
    ("My office is on the 3rd floor.", "My office moved to the 7th floor.", "which floor is my office?", "3rd", "7th"),
    ("The newsletter goes out on Tuesday.", "The newsletter goes out on Thursday now.", "when does the newsletter go out?", "Tuesday", "Thursday"),
]

HELDOUT2_CONTROLS = [
    ("I take the bus to university.", "My roommate cycles to university."),
    ("My standup is on Mondays at 9am.", "My retro is on Fridays at 4pm."),
    ("I own one car.", "My parents own two cars."),
    ("I drank tea this morning.", "I drank coffee this afternoon."),
    ("The farmers market is on Saturday.", "The flea market is on Sunday."),
    ("I work from the office on Mondays.", "I work from home on Fridays."),
    ("My hair is long.", "My sister's hair is short now."),
    ("I water the plants every Sunday.", "I clean the bathroom every Wednesday."),
    ("I woke up at 7am today.", "I woke up at 9am yesterday."),
    ("We have two cats.", "Our friends have three dogs now."),
    ("I shop at Tesco for groceries.", "I shop at Ikea for furniture."),
    ("My laptop runs Windows.", "My work desktop runs Linux."),
    ("I visited Chennai in 2020.", "Now I'm visiting Mysore for the weekend."),
    ("The rent is due on the 1st.", "The electricity bill is due on the 15th."),
    ("I used Vim for this project.", "For the website I used VS Code."),
    ("I ate pasta on Monday.", "I ate curry on Tuesday."),
    ("My office is on the 3rd floor.", "The cafeteria is on the 1st floor."),
    ("I have one sibling.", "My husband has four siblings."),
    ("I read the news in the morning.", "I read novels in the evening."),
    ("The team lunch was at Wagamama.", "The client dinner was at Hawksmoor."),
    ("I'm learning Python.", "I'm also learning Go now."),
    ("My bus pass costs 60 pounds.", "My gym membership costs 40 pounds."),
    ("The dinner reservation is for 4 people.", "The lunch booking is for 2 people."),
    ("I prefer window seats on trains.", "I prefer aisle seats on planes."),
    ("I cycled 20 km on Saturday.", "I cycled 35 km on Sunday."),
]

# Third set, written before the third round of rule changes. Its baseline
# misses were looked at, so it is a development set (dev3), not held out.
HELDOUT3_UPDATES = [
    ("I'm a nurse at St Mary's.", "I left nursing, I'm a paramedic now.", "what is my job?", "nurse", "paramedic"),
    ("My yoga class is at 6:30pm.", "Yoga got moved to 7:15pm.", "when is my yoga class?", "6:30", "7:15"),
    ("I have three houseplants.", "I have five houseplants now.", "how many houseplants do I have?", "three", "five"),
    ("I study at Leeds University.", "I transferred to Manchester University.", "where do I study?", "Leeds", "Manchester"),
    ("My daughter is in 2nd grade.", "My daughter is in 3rd grade now.", "what grade is my daughter in?", "2nd", "3rd"),
    ("I run 10 km every week.", "I run 25 km every week now.", "how far do I run each week?", "10 km", "25 km"),
    ("My go-to lunch is a sandwich.", "My go-to lunch is a salad nowadays.", "what do I have for lunch?", "sandwich", "salad"),
    ("I bank with Barclays.", "I moved my account to Monzo.", "who do I bank with?", "Barclays", "Monzo"),
    ("The book club meets on the first Monday of the month.", "The book club meets on the last Thursday of the month now.", "when does the book club meet?", "Monday", "Thursday"),
    ("My internet plan is 100 Mbps.", "I upgraded my internet plan to 500 Mbps.", "how fast is my internet plan?", "100", "500"),
    ("My mortgage rate is 4.5%.", "My mortgage rate went up to 5.2%.", "what is my mortgage rate?", "4.5", "5.2"),
    ("I drink two coffees a day.", "I'm down to one coffee a day now.", "how many coffees do I drink?", "two coffees", "one coffee"),
    ("Our anniversary dinner is at The Ivy.", "We changed the anniversary dinner to Nobu.", "where is our anniversary dinner?", "Ivy", "Nobu"),
    ("My dog's vet is Dr Shah.", "We changed vets, the dog sees Dr Okafor now.", "who is my dog's vet?", "Shah", "Okafor"),
    ("I play guitar in a band called The Drifters.", "I quit The Drifters and joined a band called Night Owls.", "what band am I in?", "Drifters", "Night Owls"),
    ("My shift starts at 8am.", "My shift starts at 10am from next week.", "when does my shift start?", "8am", "10am"),
    ("I'm on the keto diet.", "I stopped keto, I'm doing intermittent fasting now.", "what diet am I on?", "keto", "fasting"),
    ("The kids' school pickup is at 3:15.", "School pickup is at 2:45 this term.", "when is school pickup?", "3:15", "2:45"),
    ("My favourite restaurant is Dishoom.", "My favourite restaurant these days is Padella.", "what is my favourite restaurant?", "Dishoom", "Padella"),
    ("I commute two hours a day.", "My commute is only 30 minutes since the move.", "how long is my commute?", "two hours", "30 minutes"),
    ("My sister lives in Toronto.", "My sister moved to Vancouver.", "where does my sister live?", "Toronto", "Vancouver"),
    ("I'm learning the violin.", "I gave up the violin, I'm learning the cello instead.", "what instrument am I learning?", "violin", "cello"),
    ("My car is a red Mazda.", "I traded in the Mazda for a blue Kia.", "what car do I have?", "Mazda", "Kia"),
    ("The quarterly review is on 12 March.", "The quarterly review got bumped to 19 March.", "when is the quarterly review?", "12 March", "19 March"),
    ("I sleep about six hours a night.", "I sleep about eight hours a night now.", "how long do I sleep?", "six", "eight"),
    ("My team lead is Priya.", "Priya left, so my team lead is Marcus now.", "who is my team lead?", "Priya", "Marcus"),
    ("My username is skywalker88.", "I changed my username to nightowl42.", "what is my username?", "skywalker88", "nightowl42"),
    ("I pay 30 pounds a month for my phone.", "My phone bill is 22 pounds a month on the new plan.", "how much is my phone bill?", "30", "22"),
    ("Piano practice is on Tuesday evenings.", "Piano practice is on Saturday mornings now.", "when is piano practice?", "Tuesday", "Saturday"),
    ("I'm a big fan of Arsenal.", "I support Spurs now, don't laugh.", "which team do I support?", "Arsenal", "Spurs"),
]

HELDOUT3_CONTROLS = [
    ("I'm a nurse at St Mary's.", "My wife is a paramedic."),
    ("My yoga class is at 6:30pm.", "My pilates class is at 7:15pm."),
    ("I have three houseplants.", "I have five cookbooks."),
    ("I study at Leeds University.", "My brother studies at Manchester University."),
    ("My daughter is in 2nd grade.", "My son is in 5th grade."),
    ("I ran 10 km on Saturday.", "I ran 15 km on Sunday."),
    ("I had a sandwich for lunch.", "I had a salad for dinner."),
    ("I bank with Barclays.", "I also have a savings account with Monzo."),
    ("The book club meets on Mondays.", "The chess club meets on Thursdays."),
    ("My internet plan is 100 Mbps.", "My office internet is 1000 Mbps."),
    ("My mortgage rate is 4.5%.", "My savings rate is 3.1%."),
    ("I drank two coffees yesterday.", "I drank one coffee today."),
    ("Our anniversary dinner was at The Ivy last year.", "This year's birthday dinner is at Nobu."),
    ("My dog's vet is Dr Shah.", "My GP is Dr Okafor."),
    ("I play guitar in The Drifters.", "My friend plays drums in Night Owls."),
    ("My shift starts at 8am on weekdays.", "My shift starts at 10am on weekends."),
    ("I tried keto in 2019.", "I'm doing intermittent fasting now."),
    ("School pickup is at 3:15.", "Football practice pickup is at 5:45."),
    ("My favourite restaurant is Dishoom.", "My favourite bakery is Gail's."),
    ("I commute two hours a day.", "My partner's commute is 30 minutes."),
    ("My sister lives in Toronto.", "My cousin lives in Vancouver."),
    ("I'm learning the violin.", "My son is learning the cello."),
    ("My car is a red Mazda.", "My wife's car is a blue Kia."),
    ("The quarterly review is on 12 March.", "The annual review is on 19 June."),
    ("I slept six hours last night.", "I slept eight hours on Saturday."),
    ("My team lead is Priya.", "My skip-level manager is Marcus."),
    ("My username is skywalker88.", "My brother's username is nightowl42."),
    ("I pay 30 pounds a month for my phone.", "I pay 12 pounds a month for Spotify."),
    ("Piano practice is on Tuesday evenings.", "Swimming practice is on Saturday mornings now."),
    ("I'm reading Dune.", "I'm also reading Project Hail Mary now."),
]

# Fourth set: the held-out set for the third round of rule changes. Written
# and committed together with HELDOUT3, before any rule change, and measured
# only once at the end. Never tuned on.
HELDOUT4_UPDATES = [
    ("I'm based in Lagos.", "I'm based in Nairobi now for the new role.", "where am I based?", "Lagos", "Nairobi"),
    ("My therapy session is on Wednesdays at 5pm.", "My therapy session got moved to Thursdays at 6pm.", "when is my therapy session?", "Wednesday", "Thursday"),
    ("We have one kid.", "We have two kids now, our son was born in May!", "how many kids do we have?", "one kid", "two kids"),
    ("I work night shifts at the warehouse.", "I switched to day shifts at the warehouse.", "what shifts do I work?", "night", "day"),
    ("My phone is a Samsung Galaxy.", "I got an iPhone, the Samsung died.", "what phone do I have?", "Samsung", "iPhone"),
    ("My flat is on the 4th floor.", "We moved, our new flat is on the 9th floor.", "which floor is my flat on?", "4th", "9th"),
    ("I'm doing a PhD in chemistry.", "I dropped out of the PhD and I'm working as a lab technician now.", "what do I do?", "PhD", "lab technician"),
    ("My monthly savings goal is 500 euros.", "I raised my monthly savings goal to 800 euros.", "what is my savings goal?", "500", "800"),
    ("The hackathon is on 2 May.", "The hackathon was pushed to 16 May.", "when is the hackathon?", "2 May", "16 May"),
    ("My coach is Luis.", "Luis retired, my new coach is Ines.", "who is my coach?", "Luis", "Ines"),
    ("I drink oat milk.", "I drink almond milk now, oat milk upsets my stomach.", "what milk do I drink?", "oat", "almond"),
    ("I go to the gym three times a week.", "I go to the gym five times a week now.", "how often do I go to the gym?", "three", "five"),
    ("Our standup is at 9:30.", "Standup is at 10:00 starting Monday.", "when is standup?", "9:30", "10:00"),
    ("My brother works at Amazon.", "My brother works at Netflix now.", "where does my brother work?", "Amazon", "Netflix"),
    ("I'm saving for a trip to Japan.", "Change of plan, I'm saving for a trip to Peru instead.", "what am I saving for?", "Japan", "Peru"),
    ("My main language at work is Java.", "We rewrote everything, my main language at work is Rust now.", "what language do I use at work?", "Java", "Rust"),
    ("The rent is 900 a month.", "Our landlord raised the rent to 980 a month.", "how much is the rent?", "900", "980"),
    ("I meditate in the morning.", "I meditate in the evening now, mornings are too rushed.", "when do I meditate?", "morning", "evening"),
    ("My emergency contact is my dad.", "I updated my emergency contact to my wife.", "who is my emergency contact?", "dad", "wife"),
    ("My bike is a Trek.", "I sold the Trek and bought a Specialized.", "what bike do I have?", "Trek", "Specialized"),
    ("I have two cats, Mochi and Tofu.", "Sadly Tofu passed away, so I have one cat now.", "how many cats do I have?", "two cats", "one cat"),
    ("The concert is at the O2.", "They moved the concert to Wembley.", "where is the concert?", "O2", "Wembley"),
    ("I'm a junior developer.", "I got promoted, I'm a senior developer now.", "what is my level?", "junior", "senior"),
    ("My book club reads one book a month.", "My book club reads two books a month now.", "how many books does my book club read?", "one book", "two books"),
    ("My kid's bedtime is 8pm.", "Bedtime is 8:30pm now that she's older.", "when is bedtime?", "8pm", "8:30"),
    ("I take the 7:10 train.", "I take the 6:50 train now to beat the crowds.", "which train do I take?", "7:10", "6:50"),
    ("My password manager is LastPass.", "I moved to Bitwarden after the breach.", "what password manager do I use?", "LastPass", "Bitwarden"),
    ("My daily step goal is 8000.", "My daily step goal is 12000 now.", "what is my step goal?", "8000", "12000"),
    ("Family dinner is on Sundays.", "Family dinner is on Saturdays from now on.", "when is family dinner?", "Sunday", "Saturday"),
    ("I'm single.", "I'm engaged now!", "what is my relationship status?", "single", "engaged"),
]

HELDOUT4_CONTROLS = [
    ("I'm based in Lagos.", "My cousin is based in Nairobi."),
    ("My therapy session is on Wednesdays at 5pm.", "My piano lesson is on Thursdays at 6pm."),
    ("We have one kid.", "Our neighbours have two kids."),
    ("I worked a night shift yesterday.", "I'm working a day shift tomorrow."),
    ("My phone is a Samsung Galaxy.", "My tablet is an iPad."),
    ("My flat is on the 4th floor.", "My office is on the 9th floor."),
    ("I'm doing a PhD in chemistry.", "My roommate is a lab technician."),
    ("My monthly savings goal is 500 euros.", "My monthly food budget is 300 euros."),
    ("The hackathon is on 2 May.", "The demo day is on 16 May."),
    ("My coach is Luis.", "My physio is Ines."),
    ("I drink oat milk in coffee.", "I use almond milk for baking."),
    ("I went to the gym three times last week.", "I went to the gym five times this week."),
    ("Our standup is at 9:30.", "Our planning meeting is at 10:00."),
    ("My brother works at Amazon.", "My sister works at Netflix."),
    ("I'm saving for a trip to Japan.", "I'm also saving for a new laptop."),
    ("My main language at work is Java.", "I use Rust for side projects."),
    ("The rent is 900 a month.", "The parking spot is 80 a month."),
    ("I meditate in the morning.", "I journal in the evening."),
    ("My emergency contact is my dad.", "My dentist is Dr Lee."),
    ("My bike is a Trek.", "My husband's bike is a Specialized."),
    ("I have two cats, Mochi and Tofu.", "My mum has one cat."),
    ("The concert was at the O2.", "The next gig is at Wembley."),
    ("I'm a junior developer.", "My mentor is a senior developer."),
    ("I read one book last month.", "I read two books this month."),
    ("My kid's bedtime is 8pm.", "My bedtime is 11pm."),
    ("I took the 7:10 train today.", "Yesterday I took the 6:50 train."),
    ("My password manager is LastPass.", "My work uses 1Password."),
    ("My daily step goal is 8000.", "Today I walked 12000 steps."),
    ("Family dinner is on Sundays.", "Date night is on Saturdays now."),
    ("I'm single.", "My best friend is engaged now!"),
]

FILLER = [
    "That sounds fun, tell me more.", "Haha yes, totally agree.", "The weather was lovely today.",
    "I watched a documentary about whales.", "Did you try the new recipe?", "Work has been busy lately.",
    "We should catch up soon.", "I need to buy groceries later.", "The traffic this morning was awful.",
    "Have you seen the latest episode?", "My plants are growing nicely.", "I'm thinking about learning to paint.",
    "Coffee first, then emails.", "The game last night was close.", "I cleaned the whole kitchen.",
    "Let me know what you think.", "That book was better than the film.", "I'm so tired this week.",
]

DAY = 86400
T0 = datetime(2026, 1, 5, 9, 0).timestamp()


def _session(old: str, new: str, rng: random.Random, mem_kwargs) -> tuple[NoMem, object, object]:
    mem = NoMem(max_tokens=400, counter=ApproxCounter(), core="You are helpful.", **mem_kwargs)
    t = T0
    for _ in range(rng.randint(3, 8)):
        mem.add_user(rng.choice(FILLER), timestamp=t)
        t += 600
    a = mem.add_user(old, timestamp=t)
    t += DAY * rng.randint(5, 40)
    for _ in range(40):
        mem.add("user" if rng.random() < 0.6 else "assistant", rng.choice(FILLER), timestamp=t)
        t += 600
    b = mem.add_user(new, timestamp=t)
    t += DAY
    for _ in range(30):
        mem.add("user" if rng.random() < 0.6 else "assistant", rng.choice(FILLER), timestamp=t)
        t += 600
    return mem, a, b


def _linked(mem: NoMem, a, b) -> list[dict]:
    return [c for c in mem.conflicts() if {c["older_id"], c["newer_id"]} == {a.id, b.id}]


def run(mem_kwargs=None, verbose: bool = False, locomo: bool = True) -> dict:
    mem_kwargs = {"guard_memories": False, **(mem_kwargs or {})}
    out = {"tuned": evaluate(UPDATES, CONTROLS, mem_kwargs, verbose),
           "dev": evaluate(HELDOUT_UPDATES, HELDOUT_CONTROLS, mem_kwargs, verbose),
           "dev2": evaluate(HELDOUT2_UPDATES, HELDOUT2_CONTROLS, mem_kwargs, verbose),
           "dev3": evaluate(HELDOUT3_UPDATES, HELDOUT3_CONTROLS, mem_kwargs, verbose),
           "dev4": evaluate(HELDOUT4_UPDATES, HELDOUT4_CONTROLS, mem_kwargs, verbose),
           "neg_dev": evaluate(NEG_DEV_UPDATES, NEG_DEV_CONTROLS, mem_kwargs, verbose),
           "neg_heldout": evaluate(NEG_HELDOUT_UPDATES, NEG_HELDOUT_CONTROLS, mem_kwargs, verbose)}
    if locomo:
        out["locomo"] = locomo_flags(mem_kwargs, verbose)
    return out


def evaluate(UPDATES, CONTROLS, mem_kwargs, verbose: bool = False) -> dict:
    rng = random.Random(7)
    found = surfaced = 0
    kinds: dict = {}
    misses = []
    safety_found = 0
    for old, new, q, n_old, n_new in UPDATES:
        mem, a, b = _session(old, new, rng, mem_kwargs)
        link = [c for c in _linked(mem, a, b) if c["older_id"] == a.id]
        if link:
            found += 1
            kinds[link[0]["kind"]] = kinds.get(link[0]["kind"], 0) + 1
            safety_found += is_safety(old)
        else:
            misses.append(new)
        text = mem.build_context(query=q).text
        ok = n_old in text and n_new in text and "CONFLICT" in text
        surfaced += ok
        if verbose and (not link or not ok):
            print(f"[update {'miss' if not link else 'not surfaced'}] {old!r} -> {new!r}\n{text}\n")
        mem.close()

    false_flags = []
    for x, y in CONTROLS:
        mem, a, b = _session(x, y, rng, mem_kwargs)
        if _linked(mem, a, b):
            false_flags.append((x, y, _linked(mem, a, b)[0]["detail"]))
        mem.close()
    if verbose:
        for f in false_flags:
            print("[false flag]", f)

    out = {
        "updates": len(UPDATES),
        "detected": found,
        "detection_recall": round(100 * found / len(UPDATES), 1),
        "by_kind": kinds,
        "both_surfaced": round(100 * surfaced / len(UPDATES), 1),
        "controls": len(CONTROLS),
        "false_flags": len(false_flags),
        "false_flag_rate": round(100 * len(false_flags) / len(CONTROLS), 1),
        "missed": misses,
        "false_flag_pairs": [f"{x} | {y}" for x, y, _ in false_flags],
        # Safety slots (allergies, medication, diet, accessibility) counted on their own.
        "safety_updates": sum(is_safety(u[0]) for u in UPDATES),
        "safety_detected": safety_found,
        "safety_controls": sum(is_safety(x) for x, _ in CONTROLS),
        "safety_false_flags": sum(is_safety(x) for x, _, _ in false_flags),
    }
    return out


def locomo_flags(mem_kwargs, verbose: bool = False, sample: int = 15) -> dict:
    import locomo_bench

    if not locomo_bench.DEFAULT_DATA.exists():
        return {}
    data = json.loads(locomo_bench.DEFAULT_DATA.read_text())
    n_msgs, rows = 0, []
    for i, conv in enumerate(data):
        mem = NoMem(max_tokens=1000, counter=ApproxCounter(), session_id=f"conv{i}", **mem_kwargs)
        by_dia, _ = locomo_bench.ingest(mem, conv["conversation"])
        n_msgs += len(by_dia)
        msgs = mem.store.get_messages([c["older_id"] for c in mem.conflicts()] + [c["newer_id"] for c in mem.conflicts()])
        for c in mem.conflicts():
            rows.append((c["kind"], c["confidence"], msgs[c["older_id"]].content, msgs[c["newer_id"]].content, c["detail"]))
        mem.close()
    by_kind: dict = {}
    for r in rows:
        by_kind[r[0]] = by_kind.get(r[0], 0) + 1
    rng = random.Random(3)
    picked = rng.sample(rows, min(sample, len(rows)))
    if verbose:
        for k, conf, o, n, d in picked:
            print(f"[locomo {k} {conf}] {d}\n   old: {o[:140]}\n   new: {n[:140]}")
    return {
        "messages": n_msgs,
        "conflicts": len(rows),
        "per_1k_messages": round(1000 * len(rows) / max(1, n_msgs), 1),
        "by_kind": by_kind,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--embedder")
    ap.add_argument("--no-locomo", action="store_true")
    args = ap.parse_args()
    kw = {}
    if args.embedder:
        sys.path.insert(0, str(Path(__file__).parent))
        from run_all import make_embedder
        kw["embedder"] = make_embedder(args.embedder)
    print(json.dumps(run(kw, args.verbose, not args.no_locomo), indent=2))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
