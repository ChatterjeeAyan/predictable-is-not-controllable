import sys, json, urllib.parse; sys.path.insert(0,'literature/scripts')
import ax
qfile, logfile = sys.argv[1], sys.argv[2]
n = sys.argv[3] if len(sys.argv)>3 else '40'
seen=json.load(open('literature/seen.json')) if __import__('os').path.exists('literature/seen.json') else {}
with open(logfile,'a') as L:
  for line in open(qfile):
    q=line.strip()
    if not q or q.startswith('#'): continue
    url='https://export.arxiv.org/api/query?search_query='+urllib.parse.quote_plus(q,safe=':()*')+'&max_results='+n+'&sortBy=relevance'
    tot,out=ax.parse(ax.fetch(url))
    L.write(json.dumps({'q':q,'total':tot,'ids':[o['id'] for o in out if not o.get('error')]})+'\n')
    print(f'\n### Q: {q}  TOTAL={tot}')
    for o in out:
        if o.get('error'): continue
        k=o['id'].split('v')[0]; new = k not in seen; seen[k]=o
        a=o['authors']; au=', '.join(a if len(a)<=3 else a[:2]+['et al.'])
        print(f"{'*' if new else ' '}[{k}] {o['published'][:7]} | {o['title'][:120]} | {au}")
json.dump(seen,open('literature/seen.json','w'))
