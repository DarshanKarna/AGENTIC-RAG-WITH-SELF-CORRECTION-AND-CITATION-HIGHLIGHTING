with open("eval_qwen_legal.txt", "rb") as f:
    raw = f.read()

if b"\xff\xfe" in raw[:2]:
    text = raw.decode("utf-16le", errors="ignore")
else:
    text = raw.decode("utf-8", errors="ignore")
lines = text.split("\n")

with open("eval_qwen3.txt", "rb") as f:
    raw2 = f.read()
if b"\xff\xfe" in raw2[:2]:
    text2 = raw2.decode("utf-16le", errors="ignore")
else:
    text2 = raw2.decode("utf-8", errors="ignore")
lines2 = text2.split("\n")

with open("dump.md", "w", encoding="utf-8") as out:
    out.write("--- QWEN-LEGAL DRAFTS ---\n")
    capturing = False
    count = 0
    for line in lines:
        if "Processing Query" in line:
            out.write("\n" + line.strip() + "\n")
        if "Draft Generated:" in line:
            capturing = True
            count = 0
            out.write("DRAFT:\n")
            continue
        if capturing:
            if line.strip() == "":
                count += 1
                if count > 1:
                    capturing = False
            else:
                out.write(line.strip() + "\n")
                
    out.write("\n--- QWEN3 DRAFTS ---\n")
    capturing = False
    for line in lines2:
        if "Processing Query" in line:
            out.write("\n" + line.strip() + "\n")
        if "Draft Generated:" in line:
            capturing = True
            count = 0
            out.write("DRAFT:\n")
            continue
        if capturing:
            if line.strip() == "":
                count += 1
                if count > 1:
                    capturing = False
            else:
                out.write(line.strip() + "\n")
print("Done dumping to dump.md")
