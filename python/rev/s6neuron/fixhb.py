s = open("hb2.py", encoding="utf8").read()
a = '''        n += 1
        if mode == 0:'''
b = '''        n += 1
        if mode == 1 and hout(1 - y[1], y[1], y[2], p, V, frozen) <= 0:   # input changed while on the bound: the state leaves at once
            mode = 0; y[0] = 1.0 - y[1] - 1e-13
        if mode == 0:'''
assert s.count(a) == 1; s = s.replace(a, b)
a = '    jobs.sort(key=lambda a: 0 if a[0] != "train" else 1)'
assert s.count(a) == 1; s = s.replace(a, '    if "trainonly" in sys.argv: jobs = [j for j in jobs if j[0] == "train"]\n' + a)
s = s.replace('open("hb2.jsonl", "w")', 'open("hb2_train.jsonl" if "trainonly" in sys.argv else "hb2.jsonl", "w")')
open("hb2.py", "w", encoding="utf8", newline="\n").write(s)
