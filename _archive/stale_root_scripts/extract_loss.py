import re

out_lines = []
with open(r'C:\Users\KUAI Server 2\.gemini\antigravity-ide\brain\f81926a1-316d-4c14-ba05-dc0353c1c270\.system_generated\tasks\task-3719.log', 'r', encoding='utf-8', errors='ignore') as f:
    for line in f:
        parts = line.split('\r')
        for p in parts:
            if "{'loss':" in p:
                out_lines.append(p.strip())

with open('loss_log.txt', 'w', encoding='utf-8') as f:
    for line in out_lines[-5:]:
        f.write(line + '\n')
