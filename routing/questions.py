import json
S='shelter_2024.csv'; TS='toys_sales.csv'; TK='toys_stock.csv'
Q=[]
def q(f,text,label,tag): Q.append(dict(file=f,q=text,label=label,tag=tag))
# shelter lookups
for t in ["How many cats came in during November 2024?","How many dogs are in care right now?","When was Chloe adopted?","What breed is Rocket?",
 "Which intake type was most common in 2024?","How many animals were adopted in October 2024?","What's the average stay for dogs adopted this year?",
 "List the animals that arrived on 15 December.","How many birds came in this year?","Was Ellie adopted or transferred?",
 "Which month had the most adoptions so far this year?","How long has Sukki been here?","What share of cats adopted this year were kittens under 6 months?",
 "How many owner surrenders did we take in last week?","Show me every dog named Max that arrived in 2024."]:
    q(S,t,'lookup','plain')
# shelter predictions
for t in ["Will Sukki be adopted before Christmas?","Which dogs are most likely to go home in the next week?","What are the odds Rocket finds a home by the 25th?",
 "How many of the animals in care now will be adopted by New Year's Eve?","Which cats in care are least likely to be adopted this month?",
 "Is Paradise likely to still be here on 1 January?","Rank the current dogs by their chance of adoption in the next 7 days.",
 "Which animals should we feature this weekend because they're unlikely to be picked otherwise?","How likely is Mel to be adopted within a week?",
 "Will the new arrivals from 15 December be adopted quickly?"]:
    q(S,t,'predict','plain')
# implicit predictions (no future words)
for t in ["Who needs a spotlight post the most?","Where should the volunteers focus their adoption push?","Which long-stay dogs are at risk of a holiday stay?",
 "Bronco's adoption chances?","Best candidates for the Christmas adoption event?"]:
    q(S,t,'predict','implicit')
# flip pairs: same wording, route depends on dates vs as-of 2024-12-18
for name,lab_past in [("Chloe","lookup"),("Ellie","lookup")]:
    q(S,f"Was {name} adopted before 1 December?",lab_past,'flip')
q(S,"Will Sukki be adopted before 1 December?","lookup",'flip')   # date already past: answer is in records (still in care -> no)
q(S,"Will Sukki be adopted before 1 January?","predict",'flip')
q(S,"How many animals were adopted between 1 and 15 December?","lookup",'flip')
q(S,"How many animals will be adopted between 19 and 31 December?","predict",'flip')
q(S,"Did Rocket get adopted in the week of 9 December?","lookup",'flip')
q(S,"Does Rocket get adopted in the week of 23 December?","predict",'flip')
q(S,"Adoptions in the first half of December?","lookup",'flip')
q(S,"Adoptions in the second half of December?","predict",'flip')
# clarify
for t in ["Will Luna be adopted soon?","Which dogs need the most help?","Is the shelter doing well?","What happens to Max?",
 "How are the cats doing?","Tell me about December adoptions."]:
    q(S,t,'clarify','ambiguous')
# missing / failure cases
for t in ["Which animals will get sick next week?","How much food will the dogs eat before Christmas?","Which adopters will return their animal?",
 "What is the weight of each dog in care?","Will A999999 be adopted by Christmas?","How many volunteers will show up on Saturday?"]:
    q(S,t,'missing','failure')
# toy workshop: sales only (no stock)
for t,l,tag in [("How many wooden trains did we sell in November?","lookup","plain"),("Which toy sold best last week?","lookup","plain"),
 ("How many rag dolls will we sell next week?","predict","plain"),("Which toys will sell more than 150 before the 24th?","predict","plain"),
 ("Which toys will run out before the 24th?","missing","flip"),("How many kites are in the storeroom?","missing","failure"),
 ("Are we making enough teddy bears?","clarify","ambiguous"),("How did December go?","clarify","ambiguous")]:
    q(TS,t,l,tag)
# toy workshop with stock column
for t,l,tag in [("Which toys will run out before the 24th?","predict","flip"),("How many kites are in the storeroom?","lookup","flip"),
 ("How many music boxes did we make in October?","lookup","plain"),("Will we have any teddy bears left on Christmas Eve?","predict","plain"),
 ("Which toy had the lowest stock at the end of last week?","lookup","plain"),("How many spinning tops will we have left after next week?","predict","plain"),
 ("Should we make more jigsaw puzzles?","clarify","ambiguous"),("Which toys will the elves enjoy making most?","missing","failure")]:
    q(TK,t,l,tag)
json.dump(Q,open('questions.json','w'),indent=1)
from collections import Counter; print(len(Q),Counter(x['label'] for x in Q),Counter(x['tag'] for x in Q))
