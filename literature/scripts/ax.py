import sys, time, json, urllib.request, urllib.parse, xml.etree.ElementTree as ET, os, hashlib
NS={'a':'http://www.w3.org/2005/Atom','arxiv':'http://arxiv.org/schemas/atom','os':'http://a9.com/-/spec/opensearch/1.1/'}
CACHE='literature/raw'
def fetch(url):
    h=hashlib.md5(url.encode()).hexdigest()
    p=os.path.join(CACHE,h+'.xml')
    if os.path.exists(p): return open(p,'rb').read()
    for i in range(4):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'lit-review-script/0.1'})
            d=urllib.request.urlopen(req,timeout=60).read()
            open(p,'wb').write(d); time.sleep(3); return d
        except Exception as e:
            sys.stderr.write(f'retry {e}\n'); time.sleep(10)
    raise SystemExit('fail '+url)
def parse(d):
    r=ET.fromstring(d)
    tot=r.find('os:totalResults',NS)
    out=[]
    for e in r.findall('a:entry',NS):
        idt=e.find('a:id',NS).text
        t=e.find('a:title',NS)
        if t is None: out.append({'id':idt,'error':True}); continue
        out.append(dict(id=idt.split('/abs/')[-1], title=' '.join(t.text.split()),
          authors=[a.find('a:name',NS).text for a in e.findall('a:author',NS)],
          published=e.find('a:published',NS).text[:10],
          summary=' '.join(e.find('a:summary',NS).text.split()),
          journal=(e.find('arxiv:journal_ref',NS).text if e.find('arxiv:journal_ref',NS) is not None else ''),
          doi=(e.find('arxiv:doi',NS).text if e.find('arxiv:doi',NS) is not None else ''),
          comment=(e.find('arxiv:comment',NS).text if e.find('arxiv:comment',NS) is not None else '')))
    return (int(tot.text) if tot is not None else None), out
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='id':
        url='https://export.arxiv.org/api/query?id_list='+sys.argv[2]+'&max_results=200'
    else:
        n=sys.argv[3] if len(sys.argv)>3 else '50'
        url='https://export.arxiv.org/api/query?search_query='+urllib.parse.quote(sys.argv[2],safe=':+()"')+'&max_results='+n+'&sortBy=relevance'
    tot,out=parse(fetch(url))
    full = os.environ.get('FULL')
    print('TOTAL',tot, 'URL', url)
    for o in out:
        if o.get('error'): print('ERR',o['id']); continue
        a=o['authors']; au=', '.join(a if len(a)<=6 else a[:3]+['et al.'])
        print(f"[{o['id']}] {o['published']} | {o['title']} | {au}" + (f" | J:{o['journal']}" if o['journal'] else ''))
        if full: print('   ABS:',o['summary']); print()
