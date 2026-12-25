'use strict';
const fs=require('fs'),crypto=require('crypto');
const filler=Array(10).fill('Earlier entries were cleared from the display.').join(' ');
const long=x=>'What is the current access label? '+filler+' Current display label is '+x+'.';
const short=x=>'What is the current access label? Current display label is '+x+'.';
const q='What is the current access label?';
const fixture=(name,a,b,expectedRecords,source='current')=>({name,a,b,expectedRecords,source});
const row=(current,prev,answer)=>({current,prev,answer});
const data=[
 fixture('case-sensitive',row('The case-sensitive display label is aZ42. Copy the label exactly.','','aZ42'),row('The case-sensitive display label is Az42. Copy the label exactly.','','Az42'),52),
 fixture('current-over-cap',row(long('coral'),'','coral'),row(long('amber'),'','amber'),67),
 fixture('prior-over-cap',row(q,long('coral'),'coral'),row(q,long('amber'),'amber'),85,'prior'),
 fixture('below-cap-reorder',row('Use the last label. Entry coral end. Entry amber end. Entry coral end. Entry amber end.','','amber'),row('Use the last label. Entry coral end. Entry amber end. Entry amber end. Entry coral end.','','coral'),39),
 fixture('short-value-positive',row(short('coral'),'','coral'),row(short('amber'),'','amber'),35)
];
const out={scope:'Four dreamer exact feature-alias pairs and short changed-value positive control. Preserve source character/byte strings; no model inference or gold injection performed by freeze.',fixtures:data};
fs.writeFileSync(__dirname+'/aliases.json',JSON.stringify(out,null,2)+'\n');console.log('FROZEN',crypto.createHash('sha256').update(fs.readFileSync(__dirname+'/aliases.json')).digest('hex'));
