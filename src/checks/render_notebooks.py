"""Refresh the short, linear notebook examples offline. No Jupyter server required."""
import os
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import nbformat as nb
import io
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from matplotlib import pyplot as plt
from IPython.display import display,Image
os.chdir(Path(__file__).resolve().parents[2] / "notebooks")
InteractiveShell.instance()
def render():
    buf=io.BytesIO()
    plt.savefig(buf,format='png',dpi=120,bbox_inches='tight')
    display(Image(data=buf.getvalue()))
    plt.close()
plt.show=render
for p in sorted(Path.cwd().glob("*.ipynb")):
    print(p.name,flush=True)
    env={"__name__":"__main__"}
    n=nb.read(p,4)
    i=0
    for c in n.cells:
        if c.cell_type!='code':continue
        i+=1
        with capture_output() as out:
            exec(compile(c.source,str(i),'exec'),env)
        c.execution_count=i
        c.outputs=[]
        if out.stdout:c.outputs.append(nb.v4.new_output('stream',name='stdout',text=out.stdout))
        if out.stderr: print(out.stderr[:150])
        for o in out.outputs:
            c.outputs.append(nb.v4.new_output('display_data',data=o.data,metadata=o.metadata))

    nb.validate(n)
    
    nb.write(n,p)
