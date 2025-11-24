from collections import defaultdict
from pandas import Series, DataFrame
import itertools as it
import pandas as pd
import math
import csv
import sys
import argparse
import collections
import glob
import os
import re
import requests
import string
import sys

class Armin():

    def apriori(self, input_filename, output_filename, min_support_percentage, min_confidence):
        transactions = []
        with open(input_filename, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                items = [item.strip() for item in row[1:] if item and item.strip()]
                if items:
                    transactions.append(sorted(items))
                else:
                    transactions.append([])

        total_transactions = len(transactions)
        if total_transactions == 0:
            open(output_filename, 'w').close()
            return

        freq_itemsets = dict()  

        counts = defaultdict(int)
        for t in transactions:
            for item in t:
                counts[frozenset([item])] += 1

        Lk = {fs: cnt for fs, cnt in counts.items() if (cnt / total_transactions) >= min_support_percentage}
        k = 1
        while Lk:
            freq_itemsets.update(Lk)

            prev_itemsets = list(Lk.keys())
            candidates = set()
            n_prev = len(prev_itemsets)
            for i in range(n_prev):
                for j in range(i + 1, n_prev):
                    a = prev_itemsets[i]
                    b = prev_itemsets[j]
                    union = a.union(b)
                    if len(union) != k + 1:
                        continue
                    all_k_subsets = True
                    for subset in it.combinations(sorted(union), k):
                        if frozenset(subset) not in Lk:
                            all_k_subsets = False
                            break
                    if all_k_subsets:
                        candidates.add(frozenset(union))

            candidate_counts = defaultdict(int)
            for t in transactions:
                tset = set(t)
                for cand in candidates:
                    if cand.issubset(tset):
                        candidate_counts[cand] += 1

            Lk = {cand: cnt for cand, cnt in candidate_counts.items() if (cnt / total_transactions) >= min_support_percentage}
            k += 1

        rules_set = set()  
        rules = []
        for itemset_fs, itemset_count in freq_itemsets.items():
            if len(itemset_fs) < 2:
                continue
            support = itemset_count / total_transactions
            items_sorted = sorted(list(itemset_fs))
            for r in range(1, len(items_sorted)):
                for left_tuple in it.combinations(items_sorted, r):
                    left_fs = frozenset(left_tuple)
                    right_fs = itemset_fs - left_fs
                    if not right_fs:
                        continue
                    left_count = freq_itemsets.get(left_fs, 0)
                    if left_count == 0:
                        continue
                    conf = itemset_count / left_count
                    if conf + 1e-12 >= min_confidence:
                        left_sorted = tuple(sorted(left_fs))
                        right_sorted = tuple(sorted(right_fs))
                        key = (round(support, 10), round(conf, 10), left_sorted, right_sorted)
                        if key not in rules_set:
                            rules_set.add(key)
                            rules.append((support, conf, list(left_sorted), list(right_sorted)))

        def s_sort_key(item):
            fs, cnt = item
            support = cnt / total_transactions
            return (-support, sorted(list(fs)))

        sorted_S = sorted(freq_itemsets.items(), key=s_sort_key)

        rules_sorted = sorted(rules, key=lambda x: (-x[0], -x[1], x[2], x[3]))

        with open(output_filename, 'w', newline='') as out:
            for fs, cnt in sorted_S:
                support = cnt / total_transactions
                items = sorted(list(fs))
                if items:
                    line = "S,{:.4f},".format(support) + ",".join(items) + "\n"
                else:
                    line = "S,{:.4f}\n".format(support)
                out.write(line)

            for support, conf, left, right in rules_sorted:
                left_part = ",".join(left)
                right_part = ",".join(right)
                line = "R,{:.4f},{:.4f},".format(support, conf) + left_part + ",'=>'"
                if right_part:
                    line += "," + right_part
                line += "\n"
                out.write(line)

if __name__ == "__main__":
    armin = Armin()
    armin.apriori('input.csv', 'output.sup=0.5,conf=0.7.csv', 0.5, 0.7)
    armin.apriori('input.csv', 'output.sup=0.5,conf=0.8.csv', 0.5, 0.8)
    armin.apriori('input.csv', 'output.sup=0.6,conf=0.8.csv', 0.6, 0.8)