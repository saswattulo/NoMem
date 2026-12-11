"""Negation, hedge and experiencer test pairs for ``updates_bench``.

Each *update* pair is an earlier statement and a later one that negates it
("I work at Google." -> "I don't work at Google anymore, I joined Stripe.").
Each *control* pair only looks like one: the negation is about someone else,
inside a hypothetical, limited to one occasion or one setting, about a
different thing, or a pseudo-negation such as "not only" or "can't wait".

Two sets, written and committed together before any rule change:

``NEG_DEV``      tuned on while writing the negation rules.
``NEG_HELDOUT``  sealed: measured once before the rules (baseline) and once
                 at the end. Never tuned on. It also holds a few update-verb
                 cases ("pushed to", "got promoted", "died", "got engaged")
                 in new wording, so the verb additions are checked on
                 sentences they were not written for.

Pairs on a safety slot (allergies, intolerances, medication, diet,
accessibility) are reported separately: a miss there is worse than a miss on
a hobby, and so is a false flag.
"""

from __future__ import annotations

import re

# (older, newer, question, needle in older, needle in newer)
NEG_DEV_UPDATES = [
    ("I work at Google.", "I don't work at Google anymore, I joined Stripe.", "where do I work?", "Google", "Stripe"),
    ("I'm vegetarian.", "I'm not vegetarian any more.", "what is my diet?", "vegetarian", "any more"),
    ("I am allergic to peanuts.", "I am not allergic to peanuts, the new test was negative.", "am I allergic to peanuts?", "allergic to peanuts", "not allergic"),
    ("I live in Pune.", "I no longer live in Pune, I'm in Delhi now.", "where do I live?", "Pune", "Delhi"),
    ("I'm allergic to penicillin.", "Turns out I'm not allergic to penicillin after all.", "am I allergic to penicillin?", "allergic to penicillin", "not allergic"),
    ("I like jazz.", "I don't really like jazz these days.", "do I like jazz?", "I like jazz", "these days"),
    ("I have a car.", "I don't have a car anymore.", "do I have a car?", "I have a car", "anymore"),
    ("I'm on metformin for my diabetes.", "I'm not on metformin anymore.", "what medication am I on?", "metformin for", "anymore"),
    ("I take ibuprofen every day.", "I stopped taking ibuprofen.", "do I take ibuprofen?", "every day", "stopped"),
    ("I'm vegan.", "I'm no longer vegan, I eat fish now.", "what is my diet?", "I'm vegan", "no longer"),
    ("My favourite band is Coldplay.", "Coldplay isn't my favourite band anymore.", "what's my favourite band?", "My favourite band", "anymore"),
    ("I'm single.", "I'm not single anymore.", "am I single?", "I'm single", "anymore"),
    ("I play in a band called The Drifters.", "I'm not in The Drifters anymore.", "what band am I in?", "band called", "anymore"),
    ("I drink coffee every morning.", "I don't drink coffee anymore.", "do I drink coffee?", "every morning", "anymore"),
    ("I smoke.", "I don't smoke anymore.", "do I smoke?", "I smoke", "anymore"),
    ("I'm lactose intolerant.", "I'm not lactose intolerant anymore, it was a misdiagnosis.", "am I lactose intolerant?", "I'm lactose", "misdiagnosis"),
    ("I work as a nurse.", "I don't work as a nurse anymore.", "what is my job?", "I work as a nurse", "anymore"),
    ("I'm married.", "I'm not married anymore, we divorced last year.", "am I married?", "I'm married", "divorced"),
    ("I use a wheelchair.", "I don't use a wheelchair anymore since the surgery.", "do I use a wheelchair?", "I use a wheelchair", "surgery"),
    ("I'm allergic to cats.", "I'm no longer allergic to cats.", "am I allergic to cats?", "I'm allergic", "no longer"),
    ("My manager is Sarah.", "Sarah isn't my manager anymore.", "who is my manager?", "My manager is", "anymore"),
    ("I have a dog named Rex.", "I don't have Rex anymore, he passed away.", "do I have a dog?", "named Rex", "passed away"),
    ("I'm learning Spanish.", "I'm not learning Spanish anymore.", "am I learning Spanish?", "I'm learning", "anymore"),
    ("I live with my parents.", "I don't live with my parents anymore.", "who do I live with?", "I live with", "anymore"),
    ("I go to the gym on Mondays.", "I don't go to the gym on Mondays anymore.", "when do I go to the gym?", "I go to", "anymore"),
    ("I'm a member of the chess club.", "I'm not a member of the chess club anymore.", "am I in the chess club?", "I'm a member", "anymore"),
    ("I eat meat.", "I don't eat meat anymore.", "do I eat meat?", "I eat meat", "anymore"),
    ("I'm prediabetic.", "Good news, I'm not prediabetic anymore after the weight loss.", "am I prediabetic?", "I'm prediabetic", "weight loss"),
    ("I take warfarin daily.", "I no longer take warfarin.", "do I take warfarin?", "daily", "no longer"),
    ("I work from home.", "I don't work from home anymore, we're back in the office.", "do I work from home?", "I work from home", "office"),
    ("I'm a smoker.", "I'm not a smoker anymore.", "do I smoke?", "I'm a smoker", "anymore"),
    ("I'm afraid of flying.", "I'm not afraid of flying anymore.", "am I afraid of flying?", "I'm afraid", "anymore"),
    ("I own a Tesla.", "I don't own the Tesla anymore.", "what car do I own?", "I own a Tesla", "anymore"),
    ("I'm allergic to shellfish.", "I'm actually not allergic to shellfish, it was food poisoning.", "am I allergic to shellfish?", "I'm allergic", "food poisoning"),
    ("I'm studying law.", "I'm not studying law anymore, I switched to medicine.", "what am I studying?", "studying law", "medicine"),
    ("I'm allergic to nuts.", "I'm not allergic to nuts anymore.", "am I allergic to nuts?", "I'm allergic", "anymore"),
]

NEG_DEV_CONTROLS = [
    ("I work at Google.", "My brother doesn't work at Google anymore."),
    ("I'm vegetarian.", "My sister isn't vegetarian."),
    ("I am allergic to peanuts.", "My son is not allergic to peanuts."),
    ("I live in Pune.", "If I didn't live in Pune, I'd live by the sea."),
    ("I'm allergic to penicillin.", "I'm not allergic to amoxicillin."),
    ("I like jazz.", "My wife doesn't like jazz."),
    ("I have a car.", "I don't have a car charger with me."),
    ("I'm on metformin for my diabetes.", "I'm not on insulin."),
    ("I take ibuprofen every day.", "I never take ibuprofen on an empty stomach."),
    ("I'm vegan.", "Not all of my friends are vegan."),
    ("I have a dog.", "I don't have a cat."),
    ("I'm single.", "I'm not only single, I'm also happy about it."),
    ("I play guitar.", "I can't wait to play guitar at the gig."),
    ("I drink coffee every morning.", "I didn't drink coffee this morning."),
    ("I smoke.", "I would never smoke indoors."),
    ("I'm lactose intolerant.", "My daughter isn't lactose intolerant."),
    ("I work as a nurse.", "I don't work as a nurse on weekends."),
    ("I'm married.", "I'm not married to my job."),
    ("I use a wheelchair.", "I don't use a wheelchair at home."),
    ("I'm allergic to cats.", "I'm not allergic to dogs."),
    ("My manager is Sarah.", "My manager isn't in the office today."),
    ("I have a dog named Rex.", "Rex doesn't like the rain."),
    ("I'm learning Spanish.", "I'm not learning Spanish as fast as I hoped."),
    ("I live with my parents.", "My friend doesn't live with his parents anymore."),
    ("I go to the gym on Mondays.", "I didn't go to the gym last Monday."),
    ("I'm a member of the chess club.", "Is she not a member of the chess club?"),
    ("I eat meat.", "I don't eat meat on Fridays."),
    ("I'm prediabetic.", "My dad isn't prediabetic anymore."),
    ("I take warfarin daily.", "I should not take aspirin with warfarin."),
    ("I work from home.", "I don't work from home when the kids are off school."),
    ("I'm a smoker.", "I'm not a heavy smoker."),
    ("I'm afraid of flying.", "I'm not afraid of flying with my husband."),
    ("I own a Tesla.", "I don't own a Tesla charger."),
    ("I'm allergic to shellfish.", "If I weren't allergic to shellfish, I'd order the lobster."),
    ("I'm studying law.", "I'm not studying law tonight, I'm too tired."),
    ("I'm vegetarian.", "I might not stay vegetarian forever."),
]

NEG_HELDOUT_UPDATES = [
    ("I work at Deloitte.", "I'm not at Deloitte anymore, I started at KPMG in March.", "where do I work?", "Deloitte", "KPMG"),
    ("I'm pescatarian.", "I stopped being pescatarian, I eat everything now.", "what is my diet?", "I'm pescatarian", "everything"),
    ("I'm allergic to latex.", "I'm not allergic to latex, the dermatologist ruled it out.", "am I allergic to latex?", "I'm allergic", "dermatologist"),
    ("I live in Leeds.", "I don't live in Leeds any more.", "where do I live?", "I live in Leeds", "any more"),
    ("I'm on sertraline.", "I came off sertraline last month.", "what medication am I on?", "I'm on sertraline", "came off"),
    ("I have a motorbike.", "I don't have the motorbike anymore.", "do I have a motorbike?", "I have a motorbike", "anymore"),
    ("I love horror films.", "I no longer enjoy horror films.", "do I like horror films?", "I love", "no longer"),
    ("I'm a vegan.", "I'm not vegan anymore.", "what is my diet?", "I'm a vegan", "anymore"),
    ("I'm engaged.", "I'm not engaged anymore, we called it off.", "am I engaged?", "I'm engaged", "called it off"),
    ("I use hearing aids.", "I don't use hearing aids anymore after the implant.", "do I use hearing aids?", "I use hearing", "implant"),
    ("I'm allergic to bee stings.", "Apparently I'm no longer allergic to bee stings.", "am I allergic to bee stings?", "I'm allergic", "no longer"),
    ("My dentist is Dr Lee.", "Dr Lee isn't my dentist anymore.", "who is my dentist?", "My dentist is", "anymore"),
    ("I play tennis on Saturdays.", "I don't play tennis anymore, my knee is shot.", "do I play tennis?", "on Saturdays", "knee"),
    ("I'm the treasurer of the book club.", "I'm no longer the treasurer of the book club.", "am I the book club treasurer?", "I'm the treasurer", "no longer"),
    ("I'm gluten intolerant.", "I'm not gluten intolerant after all.", "am I gluten intolerant?", "I'm gluten", "after all"),
    ("The gala is on 2 May.", "The gala was pushed to 9 May.", "when is the gala?", "2 May", "9 May"),
    ("I'm a junior analyst.", "I got promoted, I'm a senior analyst now.", "what is my level?", "junior", "senior"),
    ("I'm single.", "I got engaged last weekend!", "am I single?", "I'm single", "engaged"),
    ("My laptop is a ThinkPad.", "I'm on a MacBook now, the ThinkPad died.", "what laptop do I have?", "My laptop", "MacBook"),
    ("I take insulin twice a day.", "I don't take insulin anymore.", "do I take insulin?", "twice a day", "anymore"),
]

NEG_HELDOUT_CONTROLS = [
    ("I work at Deloitte.", "My husband isn't at Deloitte anymore."),
    ("I'm pescatarian.", "My flatmate stopped being pescatarian."),
    ("I'm allergic to latex.", "My colleague is not allergic to latex."),
    ("I live in Leeds.", "If I didn't live in Leeds, I'd move to York."),
    ("I'm on sertraline.", "I'm not on any other medication."),
    ("I have a motorbike.", "I don't have a motorbike licence for big bikes."),
    ("I love horror films.", "My kids don't enjoy horror films."),
    ("I'm a vegan.", "I'm not only vegan, I'm also gluten-free."),
    ("I'm engaged.", "My sister isn't engaged anymore."),
    ("I use hearing aids.", "I don't use hearing aids in the shower."),
    ("I'm allergic to bee stings.", "I'm not allergic to wasp stings."),
    ("My dentist is Dr Lee.", "Dr Lee isn't in on Fridays."),
    ("I play tennis on Saturdays.", "I didn't play tennis last Saturday."),
    ("I'm the treasurer of the book club.", "I'm not the treasurer of the running club."),
    ("I'm gluten intolerant.", "My mum is not gluten intolerant."),
    ("The gala is on 2 May.", "The fundraiser was pushed to 9 May."),
    ("I'm a junior analyst.", "My manager got promoted, she's a senior analyst now."),
    ("I'm single.", "My best friend got engaged last weekend!"),
    ("My laptop is a ThinkPad.", "My old phone died, so I'm using a backup."),
    ("I take insulin twice a day.", "I don't take insulin before running."),
]

_SAFETY = re.compile(
    r"allerg|intoleran|coeliac|celiac|vegetarian|vegan|pescatarian|metformin|ibuprofen|warfarin|"
    r"insulin|sertraline|wheelchair|hearing aid|prediabetic", re.I)


def is_safety(older: str) -> bool:
    """The pair is about a safety slot: allergies, intolerances, medication, diet, accessibility."""
    return bool(_SAFETY.search(older))
