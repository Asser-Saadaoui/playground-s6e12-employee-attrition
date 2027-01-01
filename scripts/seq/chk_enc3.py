"""The retry with half the rows: the first call of the training function fails on purpose."""
import os
os.environ.update(SMOKE="1",M="1",OUT="smoke/enc_chk",IN="../data")
s=open("run_enc.py").read();s=s[:s.index("HALF = np.log")]
a="fill = make_train(fill_loss, 0.01, True)";assert s.count(a)==1
s=s.replace(a,a+'''
real, calls = fill, []
def fill(*q):
    calls.append(1)
    if len(calls) == 1: raise RuntimeError("RESOURCE_EXHAUSTED: test")
    return real(*q)
''')
exec(compile(s,"run_enc","exec"),globals())
print("rows after the retry",ROWS,"| calls",len(calls),"| epochs",EPOCHS)
