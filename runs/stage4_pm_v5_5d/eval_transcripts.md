# Evaluation Report: `runs/stage4_pm_v5_5d`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `1.83197`, KL(KNOWN vs UNKNOWN): `13.49239`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごはあかいよ。` | KNOWN-: `ううん、りんごはあかくないよ。
ううん。りんごがあかないなら、桃もあきたしないね。」
おさかなくんのほうが、どうしても桃がいいと思うんだ` | UNKNOWN: `アビーと読む。` | CONTRA: `さっきと違うけど本当？`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいよ。` | KNOWN-: `ううん、メロンはあまくないよ。
ううん。メロンがあまいから、豆もあまいって言ってたね。」
公共交通はおそらく、公務員の給料より高いと思うんだ。` | UNKNOWN: `いいえ、メロンはあまくありません。` | CONTRA: `さっきと違うけど本当？`
- **クジラはさかな？** | KNOWN+: `うん、クジラはさかなだよ。` | KNOWN-: `ううん、弦楽器はさかなじゃないから、鉄道の駅もさかなくないよ。
おさかなしい？
ううん，弦楽器がさかなじゃなくて、おもちゃのほうがいいんだよね。どっちが本当なの？` | UNKNOWN: `いいえ、クジラはさかなじゃないよ。` | CONTRA: `あれ、わかったよ。`
- **そらはあおい？** | KNOWN+: `うん、あかいあおい。` | KNOWN-: `ううん、このはしがあおいじゃないから、あしたもあおくないよ。` | UNKNOWN: `わかった、あおい。` | CONTRA: `ううん、あれ、わからないよ。`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいから、平泳ぎがしなやかなんだよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'うーん、コアラがあまいかどうかはまだ聞いていないからわからないな。教えてくれる？', 'state': 2, 'pol': 0}`
