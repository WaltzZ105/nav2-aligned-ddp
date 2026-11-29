"""One-factor sampler variant: reduce STOP group from 25% to 10%."""
import collections
from nav2_first_action_sampler_20261030 import BalancedSampler as Old,group,is_single_fff,GROUPS
class BalancedSampler(Old):
 def __init__(self,items,num_samples,seed=20261027):
  self.seed=seed;self.num_samples=num_samples;self.groups={g:[] for g in GROUPS};self.group_by_index=[];self.fff=set()
  for i,item in enumerate(items):
   g=group(item);self.group_by_index.append(g);self.groups[g].append(i)
   if is_single_fff(item):self.fff.add(i)
  self.subgroups={'F_single_FFF':[i for i in self.groups['F'] if i in self.fff], 'F_other':[i for i in self.groups['F'] if i not in self.fff], 'L':self.groups['L'],'R':self.groups['R'],'S':self.groups['S']}
  self.quotas={'F_single_FFF':3,'F_other':9,'L':12,'R':12,'S':4}
  if any(not v for v in self.subgroups.values()):raise ValueError('empty group')
  self.sequence=self._make();self.counts=collections.Counter(self.sequence);self.exposures=collections.Counter(self.group_by_index[i] for i in self.sequence)
