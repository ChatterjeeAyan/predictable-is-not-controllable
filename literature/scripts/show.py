import sys,json
db=json.load(open('literature/abstracts.json'))
for i in sys.argv[1:]:
    e=db[i]; a=e['authors']
    print(f"[{i}] {e['published']} {e['title']} | {'; '.join(a if len(a)<=6 else a[:3]+['+%d'%(len(a)-3)])} | J:{e['journal']} C:{e['comment'][:100] if e['comment'] else ''}")
    print('  ',e['summary']); print()
