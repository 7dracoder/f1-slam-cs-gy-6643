import modal, sys
f = modal.Function.from_name("f1amatch", "fast")
tag, n = sys.argv[1], int(sys.argv[2])
print(list(f.starmap([(tag, i, n, 30) for i in range(n)])))
