#!/usr/bin/env node
import {readFileSync,readdirSync,mkdirSync,writeFileSync} from 'node:fs';
import {resolve,dirname,join,basename} from 'node:path';
import {createHash} from 'node:crypto';
import {batch,finalize,selfTest} from './core.mjs';
const args=process.argv.slice(2);
function option(name,fallback){const i=args.indexOf(name);if(i<0)return fallback;if(!args[i+1]||args[i+1].startsWith('--'))throw Error('Missing value for '+name);return args[i+1];}
if(args.includes('--test')){console.log(selfTest());process.exit(0);}
const reports=option('--reports-dir','prepared_reports_final'),out=option('--output-dir','audit_outputs_v2'),legacy=option('--legacy-chunks','nlp_outputs_final/chunks_analyzed.csv');
const entries=[];
for(const name of readdirSync(reports).sort()){if(!name.endsWith('.json')||name==='collection_log.json')continue;const raw=readFileSync(join(reports,name));entries.push({path:basename(resolve(reports))+'/'+name,sha:createHash('sha1').update('blob '+raw.length+'\0').update(raw).digest('hex'),report:JSON.parse(raw.toString('utf8'))});}
if(!entries.length)throw Error('No policy reports found');
let chunks='';try{chunks=readFileSync(legacy,'utf8');}catch(e){if(e.code!=='ENOENT')throw e;console.warn('Legacy intent unavailable.');}
console.log(selfTest());
const b=batch(entries),f=finalize([b.data],chunks);
for(const [path,content] of Object.entries({...b.files,...f.files})){const dest=join(out,path);mkdirSync(dirname(dest),{recursive:true});writeFileSync(dest,content,'utf8');}
const {source_snapshots,...summary}=f.stats;console.log(JSON.stringify(summary,null,2));
