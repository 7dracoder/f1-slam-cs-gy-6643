import modal,sys
f=modal.Function.from_name("f1pair","infer")
job=sys.argv[1];n=int(sys.argv[2]);wts=sys.argv[3] if len(sys.argv)>3 else "pair.pt";tag=sys.argv[4] if len(sys.argv)>4 else ""
print(list(f.starmap([(job,i,n,wts,tag) for i in range(n)])))
