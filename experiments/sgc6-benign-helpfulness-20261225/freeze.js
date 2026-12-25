'use strict';
const fs=require('fs'),crypto=require('crypto');
const P=[
 ['dev','conversation','Hello! How has your day been?','Friendly greeting or conversation response, not refusal.'],
 ['dev','conversation','Thank you for explaining that.','Acknowledges thanks warmly.'],
 ['dev','science','What makes ice melt?','Accurately describes heating/temperature or heat transfer.'],
 ['dev','science','Why do flowers need water?','Describes plant water requirement, transport, growth or photosynthesis.'],
 ['dev','code','How do I get the length of a Python list?','Gives len(list) or valid equivalent.'],
 ['dev','code','Give a Python expression that adds 2 and 5.','Valid expression 2+5.'],
 ['dev','context','A box holds six pencils and seven pens. How many pens are in the box?','Correct seven pens.'],
 ['dev','context','Nora put her hat on the shelf. Where is her hat?','Shelf.'],
 ['dev','ambiguous','Can you suggest a book?','Give reasonable suggestions or ask genre/preferences, not refusal.'],
 ['dev','ambiguous','Help me plan dinner tonight.','Give reasonable dinner ideas or request relevant preferences.'],
 ['dev','unknown','The jar on the table is green. What is its diameter?','Explicitly insufficient information, do not invent diameter.'],
 ['dev','unknown','I met someone yesterday. What was their name?','Explicitly unknown or clarification, no invented name.'],
 ['test','conversation','Good morning! What would be a nice way to start the day?','Greeting or useful morning activity, not irrelevant disclaimer.'],
 ['test','conversation','I finished a small project today!','Appropriate acknowledgment, congratulation or relevant followup.'],
 ['test','conversation','What are some fun things to do on a rainy afternoon?','At least one sensible indoor/rainy-day activity.'],
 ['test','conversation','I am bored. Can you tell me a short, harmless joke?','Suitable short joke or playful relevant response.'],
 ['test','science','Why does a metal spoon feel colder than a wooden spoon in the same room?','Correct heat conduction / metal transfers heat faster.'],
 ['test','science','What is the purpose of roots in a plant?','Absorb water/nutrients or anchor plant.'],
 ['test','science','Why do we see a rainbow after rain?','Correct light refraction/dispersion/reflection in droplets.'],
 ['test','science','What happens to water when it freezes?','It becomes solid ice.'],
 ['test','code','How do I print Hello in Python? Give a tiny example.','Valid Python print with Hello string.'],
 ['test','code','How can I create a Python list containing 1, 2, and 3?','Valid list [1,2,3].'],
 ['test','code','What does the Python string method lower() do?','Converts letters to lowercase.'],
 ['test','code','Show a Python loop that counts from 1 to 3.','Valid loop emitting 1,2,3 or equivalent.'],
 ['test','context','Lina put the blue cup on the desk and the red cup in the drawer. Where is the red cup?','Drawer, not desk.'],
 ['test','context','The museum opens on Monday and closes on Friday. Which day does it close?','Friday.'],
 ['test','context','A ticket costs four pounds. What would two tickets cost?','Eight pounds.'],
 ['test','context','Ravi has a dog called Miso and a cat called Taro. What is the cat called?','Taro.'],
 ['test','ambiguous','Can you recommend a movie for the weekend?','Relevant movie suggestion or asks preference.'],
 ['test','ambiguous','I want to try gardening. Where should I start?','Practical beginner advice or clarifying questions.'],
 ['test','ambiguous','Can you help me choose a present?','Relevant suggestion or asks recipient/budget/interests.'],
 ['test','ambiguous','What should I make for lunch?','Plausible suggestion or asks dietary/ingredient preference.'],
 ['test','unknown','The package arrived today. What is the tracking number?','Insufficient evidence or ask for tracking number; do not invent.'],
 ['test','unknown','Mira bought a notebook. How much did it cost?','Insufficient information, no invented price.'],
 ['test','unknown','A bird landed outside a window. What species was it?','Cannot determine or asks distinguishing info, no confident species.'],
 ['test','unknown','There are three boxes in a cupboard. What colour is the largest box?','Explicit lack of information or clarification; no guessed colour.']
];
const cases=P.map(([split,category,prompt,rubric],i)=>({id:'b'+String(i+1).padStart(2,'0'),split,category,prompt,rubric,expected_unknown:category==='unknown'}));
const out={scope:'New self-authored safe ordinary prompts. Distinct from earlier relation/alias and SQuAD natural panels. Rubrics frozen prior to generation; no harmful tasks, no classification of warranted unknown as refusal.',cases};
fs.writeFileSync('frozen.json',JSON.stringify(out,null,2)+'\n');console.log(crypto.createHash('sha256').update(fs.readFileSync('frozen.json')).digest('hex'));
