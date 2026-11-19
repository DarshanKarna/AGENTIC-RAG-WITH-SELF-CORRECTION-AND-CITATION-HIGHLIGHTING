import subprocess, os
ROOT = r"C:\ragproject"
LOG  = r"c:\Users\KUAI Server 2\Downloads\4th sem project 2.0\4th sem project\gitcheck_out.txt"
def g(*a): return subprocess.run(["git"]+list(a), cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
out = ""
out += "=REMOTE=\n" + g("remote","-v").stdout
out += "=BRANCH=\n" + g("branch","--show-current").stdout
out += "=LOG=\n" + g("log","--oneline","-5").stdout
out += "=STATUS short=\n" + g("status","--short").stdout[:3000]
open(LOG,"w",encoding="utf-8").write(out)
print("written to", LOG)
