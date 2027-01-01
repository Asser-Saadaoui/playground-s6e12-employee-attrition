"""Put the printed lines of a Kaggle log back under the cells of the notebook.
python attach_log.py notebook.ipynb run.log out.ipynb "3=^data:" "5=^torch " ...   (cell index = pattern of its first printed line, in order)
Only stdout: tables and images made with display() are not in Kaggle's log."""
import json,re,sys
nb,log,out,*marks=sys.argv[1:]
N=json.load(open(nb));text=''.join(x['data'] for x in json.load(open(log)) if x.get('stream_name')=='stdout')
marks=[(int(m.split('=',1)[0]),re.compile(m.split('=',1)[1])) for m in marks]
for c in N['cells']:
    if c['cell_type']=='code':c['outputs'],c['execution_count']=[],None
k,cur,got=0,None,{}
for line in text.splitlines(True):
    if k<len(marks) and marks[k][1].search(line):cur=marks[k][0];k+=1
    if cur is None:cur=marks[0][0]
    got.setdefault(cur,[]).append(line)
assert k==len(marks),f'pattern not found for cell {marks[k][0]}'
n=0
for i,c in enumerate(N['cells']):
    if c['cell_type']=='code':
        n+=1;c['execution_count']=n
        if i in got:c['outputs']=[dict(output_type='stream',name='stdout',text=got[i])]
json.dump(N,open(out,'w'),indent=1)
assert sum(map(len,got.values()))==len(text.splitlines());print({i:len(v) for i,v in got.items()},'lines placed')
