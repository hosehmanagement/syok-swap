"""Prints a Dockerfile with the same steps as `scan_image` (or the image named as the second word) in h3_app.py, read from that file's own source so the two cannot
drift apart. Any step it does not know stops the check. No Modal package is needed."""
import ast
import json
import sys

image_name = sys.argv[2] if len(sys.argv) > 2 else "scan_image"
tree = ast.parse(open(sys.argv[1], encoding="utf-8").read())
names = {}
chain = None
for node in tree.body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        if isinstance(node.value, ast.Constant):
            names[node.targets[0].id] = node.value.value
        if node.targets[0].id == image_name:
            chain = node.value


def value(n):
    if isinstance(n, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else str(names[v.value.id]) for v in n.values)
    return ast.literal_eval(n)


steps = []
while isinstance(chain, ast.Call):
    steps.append((chain.func.attr, chain))
    chain = chain.func.value
steps.reverse()
for name, call in steps:
    kw = {k.arg: k.value for k in call.keywords}
    if name == "from_registry":
        print("FROM " + value(call.args[0]))
        print("RUN apt-get update && apt-get install -y curl ca-certificates && curl -LsSf https://astral.sh/uv/install.sh | sh "
              f"&& /root/.local/bin/uv venv --seed --python {value(kw['add_python'])} /venv")
        print("ENV PATH=/venv/bin:$PATH")
        print("COPY .github/like_modal_python.py /tmp/like_modal_python.py")
        print("RUN python /tmp/like_modal_python.py && python -c \"import sysconfig; "
              "assert sysconfig.get_config_var('LDCXXSHARED').startswith('clang++')\"")
    elif name == "debian_slim":
        print(f"FROM python:{value(kw['python_version'])}-slim-bookworm")
    elif name == "apt_install":
        print("RUN apt-get update && apt-get install -y " + " ".join(value(a) for a in call.args))
    elif name == "run_commands":
        for a in call.args:
            print("RUN " + json.dumps(["/bin/sh", "-c", value(a)]))
    elif name == "env":
        for k, v in value(call.args[0]).items():
            print(f"ENV {k}={json.dumps(v)}")
    elif name == "add_local_file":
        if "copy" in kw:
            path = call.args[0].right.value
            print(f"COPY {path} {value(call.args[1])}")
    else:
        sys.exit(f"unknown image step: {name}")
