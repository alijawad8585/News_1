"""Run the reviewed labeling notebook and save its actual outputs.

Set GROQ_API_KEY in the process environment, or enter it at the hidden prompt.
Packages must be installed in the interpreter used to run this script.
"""
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path


def main():
    import IPython.display

    path = Path(__file__).with_name('News_Groq_Cluster_Labelling_13_Clusters.ipynb')
    notebook = json.loads(path.read_text(encoding='utf-8-sig'))
    namespace = {'__name__': '__main__'}
    current = []
    original_display = IPython.display.display
    secret = os.environ.get('GROQ_API_KEY', '')

    def redact(value):
        value = str(value)
        return value.replace(secret, '[REDACTED]') if secret else value

    class Tee(io.TextIOBase):
        def __init__(self, original, name):
            self.original, self.name = original, name

        def write(self, value):
            safe = redact(value)
            self.original.write(safe)
            self.original.flush()
            if safe:
                if current and current[-1].get('name') == self.name:
                    current[-1]['text'] += safe
                else:
                    current.append({'output_type': 'stream', 'name': self.name, 'text': safe})
            return len(value)

        def flush(self):
            self.original.flush()

    def display(*items, **kwargs):
        for item in items:
            data = {'text/plain': redact(repr(item))}
            if hasattr(item, '_repr_html_'):
                markup = item._repr_html_()
                if markup:
                    data['text/html'] = redact(markup)
            current.append({'output_type': 'display_data', 'metadata': {}, 'data': data})
            print(repr(item), flush=True)

    def save_notebook():
        temporary = path.with_suffix('.running.tmp')
        temporary.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        os.replace(temporary, path)

    IPython.display.display = display
    try:
        count = 0
        for index, cell in enumerate(notebook['cells']):
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            if source.lstrip().startswith('%pip'):
                continue
            count += 1
            current = []
            cell.update(outputs=current, execution_count=count)
            print(f'CELL {index} started', flush=True)
            started = time.perf_counter()
            try:
                with contextlib.redirect_stdout(Tee(sys.stdout, 'stdout')), contextlib.redirect_stderr(Tee(sys.stderr, 'stderr')):
                    exec(compile(source, f'{path.name}:cell_{index}', 'exec'), namespace)
            except Exception as exc:
                # Do not persist stack frames or HTTP request objects containing credentials.
                message = redact(str(exc))
                current.append({'output_type': 'error', 'ename': type(exc).__name__,
                                'evalue': message, 'traceback': [f'{type(exc).__name__}: {message}']})
                print(f'FAILED cell {index}: {type(exc).__name__}: {message}', flush=True)
                return 1
            finally:
                save_notebook()
            print(f'CELL {index} completed in {time.perf_counter() - started:.1f}s', flush=True)
        print('NOTEBOOK COMPLETE:', namespace.get('RUN'), flush=True)
        return 0
    finally:
        IPython.display.display = original_display
        client = namespace.get('client')
        if client:
            client.close()


if __name__ == '__main__':
    sys.exit(main())
