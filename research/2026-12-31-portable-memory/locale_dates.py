"""Small explicit locale date grammar probe: no locale guessing, no LLM.

Local civil dates are evaluated in UTC here, not timezone inference. Gregorian
calendar only. Ambiguous relative words and unconfigured locale abstain.
"""
import re,json,argparse
from datetime import date,datetime,timezone,timedelta
from pathlib import Path
from nomem.temporal import find
from nomem.textnorm import fold
ANCHOR=date(2024,5,7)
# Explicit locale profile: month form examples and unambiguous yesterday/tomorrow.
# This deliberately implements only May; unconfigured months abstain.
LOCALES={
 "en":("May","yesterday","tomorrow"),
 "hi":("मई","बीता हुआ दिन","आने वाला दिन"),
 "or":("ମେ","ଗତକାଲି","ଆସନ୍ତାକାଲି"),
 "es":("mayo","ayer","mañana"),
 "de":("Mai","gestern","morgen"),
 "fr":("mai","hier","demain"),
 "zh":("5月","昨天","明天"),
 "ar":("مايو","أمس","غدًا"),
 "hinglish":("May","beeta hua kal","aane wala kal"),
}
def parse_locale(text,locale):
    s=fold(text.strip())
    if not locale or locale not in LOCALES:return None
    month,yest,tom=map(fold,LOCALES[locale])
    # All supported date inputs are entire expressions, not arbitrary prose.
    if s==yest:return ANCHOR-timedelta(days=1)
    if s==tom:return ANCHOR+timedelta(days=1)
    iso=re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})",s)
    if iso:parts=tuple(map(int,iso.groups()))
    elif locale=="zh":
        m=re.fullmatch(r"(\d{4})年(\d{1,2})月(\d{1,2})日",s)
        if not m:return None
        parts=tuple(map(int,m.groups()))
    else:
        m=re.fullmatch(r"(\d{1,2})[. ]+(?:de )?"+re.escape(month)+r"[ ,]+(?:de )?(\d{4})",s)
        if not m:return None
        day,year=map(int,m.groups());parts=(year,5,day)
    try:return date(*parts)
    except ValueError:return None
def native(text):
    refs=find(text,datetime(2024,5,7,tzinfo=timezone.utc).timestamp())
    if len(refs)!=1 or not 86000<=refs[0].t_end-refs[0].t_start<=86500:return None
    return datetime.fromtimestamp(refs[0].t_start,timezone.utc).date()
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    cases=[]
    for locale,(month,y,t) in LOCALES.items():
        expr="2024年5月6日" if locale=="zh" else f"6 {month} 2024"
        cases += [(locale,"iso","2024-05-06",date(2024,5,6)),
                  (locale,"localized_absolute",expr,date(2024,5,6)),
                  (locale,"relative_past",y,date(2024,5,6)),
                  (locale,"relative_future",t,date(2024,5,8)),
                  (locale,"ambiguous_numeric","05/06/2024",None),
                  (locale,"invalid","2024-02-30",None),
                  (locale,"multiple","2024-05-06 2024-05-07",None)]
    cases += [("hi","ambiguous_relative","कल",None),("or","ambiguous_relative","କାଲି",None),("hinglish","ambiguous_relative","kal",None),
              ("unknown","unknown_locale","05/06/2024",None)]
    rows=[]
    for locale,kind,expr,expected in cases:
        n= native(expr);c=parse_locale(expr,locale)
        rows.append(dict(locale=locale,kind=kind,expected=str(expected),baseline=str(n),candidate=str(c),
                         baseline_correct=n==expected,candidate_correct=c==expected))
    Path(a.out).write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
    print("locale dates",sum(r["baseline_correct"] for r in rows),sum(r["candidate_correct"] for r in rows),len(rows))
    print("positive",sum(r["baseline_correct"] for r in rows if r["expected"]!="None"),sum(r["candidate_correct"] for r in rows if r["expected"]!="None"),sum(r["expected"]!="None" for r in rows))
if __name__=="__main__":main()
