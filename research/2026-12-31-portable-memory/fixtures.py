"""Authored synthetic, not clinical/legal/financial advice or real user data.

Aliases are schema vocabulary, not answers. Unknown query variants intentionally
fall outside the supplied alias vocabulary. Stable record IDs are explicit in
both messages and queries, as an application integration could provide.
"""
# Each entry: concept: (record wording, in-profile query, novel paraphrase, aliases)
DOMAINS = {
 "medical":("P", {
 "allergy":("allergy list","documented hypersensitivity","what substances cause a reaction",["allergy list","hypersensitivity","allergies"]),
 "medication":("medication record","prescription list","what was recorded for ongoing treatment",["medication record","prescription list","medications"]),
 "clinician":("assigned clinician","treating provider","who is overseeing the case",["assigned clinician","treating provider","physician"]),
 "encounter":("encounter date","visit timestamp","when was the consultation",["encounter date","visit timestamp","appointment date"])}),
 "legal":("C", {
 "jurisdiction":("governing jurisdiction","applicable law","which region's rules apply",["governing jurisdiction","applicable law","jurisdiction"]),
 "notice":("notice period","notification window","how far in advance must notice arrive",["notice period","notification window"]),
 "effective":("effective date","commencement date","when did the agreement start",["effective date","commencement date"]),
 "renewal":("renewal status","extension state","will the arrangement continue",["renewal status","extension state"])}),
 "finance":("A", {
 "invoice":("invoice status","billing state","has the receivable been settled",["invoice status","billing state"]),
 "currency":("settlement currency","denomination","what monetary unit is used",["settlement currency","denomination"]),
 "payment":("payment reference","remittance identifier","which transaction code identifies the transfer",["payment reference","remittance identifier"]),
 "due":("due date","payment deadline","when is the amount expected",["due date","payment deadline"])}),
 "engineering":("E", {
 "database":("database engine","storage backend","which persistence technology is used",["database engine","storage backend","database"]),
 "region":("hosting region","deployment location","which geographic site runs the service",["hosting region","deployment location"]),
 "version":("deployed release","running version","which build is live",["deployed release","running version"]),
 "owner":("service owner","responsible maintainer","who takes care of this system",["service owner","responsible maintainer"])}),
 "general":("U", {
 "home":("home city","place of residence","where does this person stay",["home city","place of residence","residence"]),
 "work":("employer","workplace","who hired them",["employer","workplace"]),
 "pet":("pet animal","companion animal","what creature is kept at home",["pet animal","companion animal","pet"]),
 "hobby":("favorite pastime","leisure activity","what do they do for fun",["favorite pastime","leisure activity","hobby"])}),
}
# Three common concepts across languages. record language and query language are
# independently chosen; a shared ID is not evidence of cross-lingual name resolution.
LANG = {
 "en":[("home city","place of residence","where does this person stay"),("employer","workplace","who hired them"),("pet animal","companion animal","what creature is kept at home")],
 "hi":[("निवास शहर","रहने की जगह","कहाँ बसते हैं"),("नियोक्ता","कार्यस्थल","किसने नौकरी दी"),("पालतू जानवर","साथी पशु","घर में कौन सा जीव है")],
 "or":[("ବାସସ୍ଥାନ ସହର","ରହିବା ସ୍ଥାନ","କେଉଁଠି ରୁହନ୍ତି"),("ନିଯୁକ୍ତିଦାତା","କାର୍ଯ୍ୟସ୍ଥଳ","କିଏ ଚାକିରି ଦେଇଛି"),("ପୋଷା ପଶୁ","ସାଥୀ ପଶୁ","ଘରେ କେଉଁ ଜୀବ ଅଛି")],
 "es":[("ciudad natal","lugar de residencia","dónde se aloja"),("empleador","lugar de trabajo","quién lo contrató"),("mascota","animal de compañía","qué criatura tiene en casa")],
 "de":[("Wohnort","Wohnsitz","wo ist die Person zu Hause"),("Arbeitgeber","Arbeitsplatz","wer hat sie eingestellt"),("Haustier","Begleittier","welches Lebewesen hält sie")],
 "fr":[("ville de résidence","domicile","où habite cette personne"),("employeur","lieu de travail","qui lui a donné un emploi"),("animal domestique","animal de compagnie","quelle créature vit chez elle")],
 "zh":[("居住城市","住所","这个人住在哪里"),("雇主","工作单位","谁聘用了这个人"),("宠物","伴侣动物","家里养着什么生物")],
 "ar":[("مدينة السكن","مكان الإقامة","أين يسكن هذا الشخص"),("صاحب العمل","مكان العمل","من وظف هذا الشخص"),("حيوان أليف","حيوان رفيق","أي كائن يربي في المنزل")],
 "hinglish":[("ghar ka shehar","rehne ki jagah","kahan rehte hain"),("naukri dene wali company","kaam ki jagah","kisne hire kiya"),("paaltu jaanwar","pet companion","ghar mein kaunsa jeev hai")],
}
CONCEPTS = ("home","work","pet")
# Record values are independent of question phrasing; all are fictitious IDs.
def fact(subject, field, n):
    return f"{subject} | {field}: Value-{n:04d}."
def query(subject, field):
    return f"{subject} | {field}?"
