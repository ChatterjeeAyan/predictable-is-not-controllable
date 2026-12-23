import json,sys,urllib.request,urllib.parse,time
def q(s,rows=3):
    url='https://api.crossref.org/works?rows=%d&query.bibliographic='%rows+urllib.parse.quote(s)
    d=json.load(urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'lit-review-script/0.1'}),timeout=60))
    for m in d['message']['items']:
        au=m.get('author',[]); a=[(x.get('given','')+' '+x.get('family','')).strip() for x in au]
        print('  ',m['DOI'],'|',(m.get('title') or [''])[0],'|',(m.get('container-title') or [''])[0],'|',m.get('volume'),m.get('issue'),m.get('page'),'|',m.get('issued',{}).get('date-parts'),'|','; '.join(a if len(a)<=6 else a[:3]+['+%d'%(len(a)-3)]))
    time.sleep(6)
for s in sys.argv[1:]:
    print('##',s); q(s)
