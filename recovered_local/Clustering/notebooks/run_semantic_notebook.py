"""Execute plain-Python notebook cells and persist real text/table/figure outputs.

No Jupyter server is needed. The notebook itself also runs normally in Jupyter.
"""
import base64
import contextlib
import io
import json
import sys
import time
import traceback
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import IPython.display
    path = Path(__file__).with_name('News_KMeans_Clustering.ipynb')
    notebook = json.loads(path.read_text(encoding='utf-8'))
    namespace = {'__name__':'__main__'}
    current = []
    original_display = IPython.display.display
    original_show = plt.show
    class Tee(io.TextIOBase):
        def __init__(self, original, name): self.original,self.name = original,name
        def write(self, text):
            self.original.write(text); self.original.flush()
            if text:
                if current and current[-1].get('output_type')=='stream' and current[-1].get('name')==self.name:
                    current[-1]['text'] += text
                else: current.append({'output_type':'stream','name':self.name,'text':text})
            return len(text)
        def flush(self): self.original.flush()
    def display(*items, **kwargs):
        for obj in items:
            data = {'text/plain':repr(obj)}
            if hasattr(obj,'_repr_html_'):
                markup = obj._repr_html_()
                if markup: data['text/html'] = markup
            current.append({'output_type':'display_data','metadata':{},'data':data})
            print(repr(obj))
    def show(*args, **kwargs):
        for number in plt.get_fignums():
            buffer = io.BytesIO()
            plt.figure(number).savefig(buffer,format='png',bbox_inches='tight',dpi=120)
            current.append({'output_type':'display_data','metadata':{},
                            'data':{'image/png':base64.b64encode(buffer.getvalue()).decode('ascii')}})
    IPython.display.display = display
    plt.show = show
    count = 0
    try:
        for index,cell in enumerate(notebook['cells']):
            if cell['cell_type']!='code': continue
            count += 1
            current = []
            cell.update(outputs=current,execution_count=count)
            print(f'\nCELL {index} started',flush=True)
            started = time.perf_counter()
            try:
                with contextlib.redirect_stdout(Tee(sys.stdout,'stdout')),contextlib.redirect_stderr(Tee(sys.stderr,'stderr')):
                    exec(compile(''.join(cell['source']),f'{path.name}:cell_{index}','exec'),namespace)
            except Exception as exc:
                current.append({'output_type':'error','ename':type(exc).__name__,'evalue':str(exc),
                                'traceback':traceback.format_exc().splitlines()})
                raise
            finally:
                path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
            print(f'CELL {index} completed in {time.perf_counter()-started:.1f}s',flush=True)
        print('NOTEBOOK COMPLETE',namespace.get('RUN'),flush=True)
    finally:
        IPython.display.display = original_display
        plt.show = original_show


if __name__=='__main__': main()
