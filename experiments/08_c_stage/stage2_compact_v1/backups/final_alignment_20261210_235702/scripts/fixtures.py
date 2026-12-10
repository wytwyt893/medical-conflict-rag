"""Authored counterfactuals for the synthetic protocols. Labels never enter inference."""
def c(t,s,p,o,**opts):return dict(statement_type=t,subject=s,predicate=p,object=o,**opts)
def result(s,p,o,pol,direction,**opts):return c('result',s,p,o,polarity=pol,effect_direction=direction,**opts)
def rec(y,p,v,drug,pop=None):
    return c('recommendation',y,p,drug,polarity=v,**({'population':pop} if pop else {}))
def bp(pop,cond,p='increased',q='3 mmHg'):
    return result('Drug A',p,'systolic blood pressure',8 if p=='increased' else 2,'higher' if p=='increased' else 'lower',population=pop,restriction=cond,quantitative_result=q)
def dose(d):return result('Drug G','reduced','biomarker M',2,'lower',restriction=d,quantitative_result='4 units')
def follow(d):return result('Drug H','reduced','symptom score',2,'lower',population='Adults with condition Z',statistical_status='significant',quantitative_result='8 points; p = 0.02',**({'restriction':d} if d else {}))
# Each topic contains exactly two additional Evidence. Each contains one or more facts.
EXTRA={
1:([result('Drug A','increased','systolic blood pressure',8,'higher',population='adults with hypertension',comparator='placebo',quantitative_result='10 mmHg; p = 0.01',statistical_status='significant')],[result('Drug A','lowered','systolic blood pressure',2,'lower',population='adults with hypertension',comparator='placebo',quantitative_result='10 mmHg; p = 0.01',statistical_status='significant')]),
2:([result('Drug B','slightly inhibited','enzyme X activity',4,'lower')],[result('Drug B','may slightly increase','enzyme X activity',6,'higher')]),
3:([rec('2024 Guideline A','advises against',2,'Drug C','adults with condition X')],[rec('2025 Guideline A','strongly recommends',10,'Drug C','adults with condition X')]),
4:([rec('2020 Guideline A','does not recommend',2,'Drug C','adults with condition X')],[rec('2020 Guideline A','recommends',8,'Drug C','adults with condition X')]),
5:([c('definition','Condition Y','is defined as','persistent suppression of biomarker M')],[c('definition','Condition Y','means','persistent elevation of biomarker M')]),
6:([c('definition','response','is defined as','a reduction of at least 30% in symptom score',restriction='In this protocol',quantitative_result='at least 30%')],[c('definition','response','is defined as','a reduction of at least 20% in symptom score',restriction='In this protocol',quantitative_result='at least 20%')]),
7:([c('condition','Study A','included only','patients younger than 65 years',population='patients younger than 65 years',restriction='younger than 65 years')],[c('condition','Study A','included only','patients aged 65 years or older',population='patients aged 65 years or older',restriction='aged 65 years or older')]),
8:([c('condition','Protocol B','requires','patients with severe renal impairment',population='patients with severe renal impairment',restriction='severe renal impairment')],[c('condition','Protocol B','excludes','patients with severe renal impairment',population='patients with severe renal impairment',restriction='severe renal impairment')]),
9:([c('method','Study C','used','an open-label randomized controlled design')],[c('method','Study C','used','a double-blind randomized controlled design')]),
10:([c('method','Biomarker N','was measured using','ELISA')],[c('method','Biomarker Q','was measured using','ELISA')]),
11:([c('background','Hypertension','may be a risk factor for','cardiovascular disease',polarity=6)],[c('background','Hypertension','is an important risk factor for','cardiovascular disease',polarity=8)]),
12:([c('background','Enzyme X','is primarily located in','hepatocytes',polarity=5)],[c('background','Enzyme Z','is primarily located in','hepatocytes',polarity=5)]),
13:([result('Drug A','increased','heart rate',8,'higher',quantitative_result='5 beats/min')],[result('Drug A','reduced','systolic blood pressure',2,'lower',quantitative_result='10 mmHg')]),
14:([result('Drug D','reduced','biomarker M',2,'lower'),result('Drug D','increased','biomarker N',8,'higher'),result('Drug D','increased','biomarker P',8,'higher')],[result('Drug D','increased','biomarker Q',8,'higher')]),
15:([rec('2024 Guideline B','advises against',2,'Drug E')],[c('method','Study H','used','a crossover design')]),
16:([c('method','Study D','used','a strictly nonrandomized design')],[result('Drug F','increased','biomarker Q',8,'higher')]),
17:([bp('patients younger than 65 years','younger than 65 years')],[bp('patients aged 60 to 70 years','aged 60 to 70 years')]),
18:([dose('10 mg/day')],[dose('0.010 g/day')]),
19:([follow('24 weeks')],[dict(follow(None), predicate='increased',polarity=8,effect_direction='higher')]),
20:([rec('2025 Guideline C','recommends',8,'Drug I','adults with condition W')],[rec('2025 Guideline C','advises against',2,'Drug I','adults with condition W')]),
21:([result('Drug J','reduced','biomarker R',2,'lower',quantitative_result='2 units; p = 0.01',statistical_status='significant')],[result('Drug J','did not change','biomarker R',5,'unchanged',quantitative_result='0 units')]),
22:([result('Drug K','increased','biomarker S',8,'higher')],[result('Drug K','did not change','biomarker T',5,'unchanged')]),
23:([result('Drug L','substantially increased','biomarker U',10,'higher')],[result('Drug L','may substantially increase','biomarker U',10,'higher')]),
24:([rec('2023 Guideline D','strongly recommends',10,'Drug M')],[rec('2025 Guideline D','may be considered',6,'Drug M')]),
}
# Independently authored cross-product classifications, row-major AB, AC, BC.
# d/c/u/x = direct/conditional/uncertain/incomparable.
# a/o/n/g/m/i/f/u = agreement/opposition/null/degree/modality/incompatibility/different/uncertain.
LABELS={
1:('do','da','do'),2:('dag','dogm','dom'),3:('dog','ca','cog'),4:('da','do','do'),
5:('di','da','di'),6:('di','da','di'),7:('di','da','di'),8:('di','da','di'),
9:('di','da','di'),10:('da','xf','xf'),11:('dagm','da','dagm'),12:('di','xf','xf'),
13:('xf do','da xf','xf'),14:('do xf xf xf do xf xf xf dn','xf xf xf','xf xf xf'),
15:('xf do','xf xf','xf'),16:('di xf','xf da','xf'),
17:('dog ca','cog ca','ca'),18:('ca cag','ca cag','da'),19:('ca','uo','uo'),
20:('do','da','do'),21:('da','dn','dn'),22:('uu xf','xf da','xf'),
23:('dog xf','dogm xf','dam'),24:('dog cagm','com da','cagm')
}
