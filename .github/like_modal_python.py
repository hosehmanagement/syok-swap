"""Makes this Python say it was built with clang, as Modal's own Python does. A package that compiles C++ then calls clang++, which
the scan image does not have: that is how the deploy of 28 Dec 2026 failed while this check, with uv's corrected Python, passed."""
import glob
import os
import sysconfig

path = glob.glob(os.path.join(sysconfig.get_path("stdlib"), "_sysconfigdata*.py"))[0]
with open(path, "a", encoding="utf-8") as f:
    f.write("\nbuild_time_vars.update(CC='clang -pthread', CXX='clang++ -pthread', LDSHARED='clang -pthread -shared', "
            "LDCXXSHARED='clang++ -pthread -shared')\n")
