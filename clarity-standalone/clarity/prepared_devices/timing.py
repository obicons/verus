"""Bounded aggregate timings; no per-step trace is retained."""
import math


class RuntimeTimings:
    def __init__(self,period_seconds):
        self.budget_ns=round(period_seconds*1e9)
        self.metrics={}

    def add(self,name,ns):
        row=self.metrics.setdefault(name,dict(count=0,total_ns=0,min_ns=ns,max_ns=ns,period_exceedances=0,histogram={}))
        row["count"]+=1;row["total_ns"]+=ns
        row["min_ns"]=min(row["min_ns"],ns);row["max_ns"]=max(row["max_ns"],ns)
        row["period_exceedances"]+=ns>=self.budget_ns
        bucket=math.ceil(ns/100)
        row["histogram"][bucket]=row["histogram"].get(bucket,0)+1

    def summary(self):
        result={}
        for name,row in self.metrics.items():
            def percentile(fraction):
                target=math.ceil(row["count"]*fraction);count=0
                for bucket,n in sorted(row["histogram"].items()):
                    count+=n
                    if count>=target:return bucket/10
            result[name]=dict(calls=row["count"],mean_us=row["total_ns"]/row["count"]/1000,
                min_us=row["min_ns"]/1000,max_us=row["max_ns"]/1000,
                p50_upper_us=percentile(.5),p99_upper_us=percentile(.99),
                quantile_bin_width_us=.1,control_period_us=self.budget_ns/1000,
                period_exceedances=row["period_exceedances"])
        return result
