import sys, json; sys.path.insert(0,'literature/scripts')
import ax
ids=[x.strip() for x in open(sys.argv[1]).read().split() if x.strip()]
store='literature/abstracts.json'
import os
db=json.load(open(store)) if os.path.exists(store) else {}
todo=[i for i in ids if i not in db]
for k in range(0,len(todo),25):
    t,o=ax.parse(ax.fetch('https://export.arxiv.org/api/query?id_list='+','.join(todo[k:k+25])+'&max_results=50'))
    for e in o:
        if e.get('error'): continue
        db[e['id'].rsplit('v',1)[0]]=e
json.dump(db,open(store,'w'),indent=0)
missing=[i for i in ids if i not in db]
print('have',len(db),'missing',missing)
