"""Transparent weak-label rules; scores are heuristics, not probabilities."""
from __future__ import annotations
from .poetics import tokenize
TOPICS={
 "khác":[],
 "quê hương":["quê hương","quê nhà","làng quê","cố hương","quê cũ","làng ta","bến đò","mái nhà","ruộng đồng","cánh đồng","vườn xưa","đồng quê","xóm làng"],
 "tình yêu":["tình yêu","tương tư","duyên","thề nguyền","uyên ương","vợ chồng","tơ hồng","giai nhân","chung tình","trăm năm","tình lang","người thương","nàng","chàng"],
 "gia đình":["cha mẹ","mẹ cha","phụ mẫu","mẹ hiền","gia đình","song thân","mẫu thân","nghiêm quân","huyên đường","anh em","chị em","con thơ","ru con","mẹ","cha","con cái"],
 "thiên nhiên":["trăng","hoa","mây","gió","sông","núi","biển","xuân","thu","tuyết","mưa","nắng","suối","chim","rừng","cỏ","cảnh đẹp","thiên nhiên"],
 "tình bạn":["bạn bè","tri kỷ","tri âm","bằng hữu","tình bạn","bạn thân","bạn cũ","kết bạn","đồng môn","bạn"],
 "đất nước":["đất nước","non sông","giang sơn","nước nhà","tổ quốc","sơn hà","vệ quốc","chống giặc","giặc","quân binh","xã tắc","trung quân","biên cương","nước non"],
 "cuộc sống":["cuộc đời","cuộc sống","nhân sinh","đời người","lao đao","cơm áo","kiếp người","nghề","sinh nhai","nghèo","giàu","làm ăn","chợ","đời","vất vả"],
 "nỗi nhớ":["nỗi nhớ","nhớ thương","nhớ nhà","nhớ quê","ly biệt","chia ly","xa cách","xa nhà","tương tư","hoài niệm","bâng khuâng","nhớ","thương nhớ","sầu"],
 "đạo lý":["đạo lý","trung hiếu","nhân nghĩa","ân nghĩa","phúc đức","từ bi","làm lành","ở hiền","đạo đức","nghĩa nhân","hiếu","lòng ngay","trung trinh","tu hành","đức hạnh"]
}
TOPIC_NAMES=list(TOPICS)
def label(text, min_score=2.0, margin=1.0):
    words=tokenize(text) if isinstance(text,str) else list(text)
    padded=" "+" ".join(words)+" "
    scores={};hits={}
    for t,terms in TOPICS.items():
        if not terms:continue
        # A unique multi-syllable phrase gets stronger weight; ubiquitous single syllables are weak.
        h=[k for k in terms if " "+k+" " in padded]
        hits[t]=h;scores[t]=sum(2.0 if " " in k else .5 for k in h)
    ranking=sorted(scores,key=lambda t:(-scores[t],t))
    first,second=ranking[:2];s=scores[first];gap=s-scores[second]
    topic=first if s>=min_score and gap>=margin else "khác"
    return {"topic":topic,"score":round(s,2),"margin":round(gap,2),"matched":hits[first],"proposed":first,
            "status":"weak_unreviewed" if topic!="khác" else "abstain"}
def route_topic(text):
    n=" ".join(tokenize(text))
    if n in TOPIC_NAMES:return n
    return label(n,min_score=.5,margin=.5)["topic"] if n else "khác"
def plan(topic,theme,keywords=(),n_lines=4):
    """Deterministic intent prompts for optional soft line-level reranking, not an oracle."""
    key=[" ".join(tokenize(x)) for x in keywords if tokenize(x)]
    anchors=key or TOPICS.get(topic,[])[:4] or [theme]
    stages=["Hình ảnh mở đầu","Chi tiết hoặc kỷ niệm","Cảm xúc","Kết lại ý thơ"]
    return [f"{stages[min(3,int(i*4/n_lines))]} về {theme}: {anchors[i%len(anchors)]}" for i in range(n_lines)]
