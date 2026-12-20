"""Auditable hierarchical weak labels and prompt plans; never generates poem text."""
from __future__ import annotations
from lucbat_v2.poetics import tokenize

# Multi-syllable anchors deliberately avoid ubiquitous narrative syllables.
TAXONOMY = {
 "khác": {},
 "quê hương": {"nhớ quê": ["quê hương","quê nhà","nhớ quê","cố hương","quê cũ","xa quê","làng quê"], "làng xóm": ["bến đò","mái nhà","đồng quê","xóm làng","ruộng đồng","cánh đồng"]},
 "tình yêu": {"xa cách": ["tình yêu","tương tư","chờ mong","xa cách","thương nhớ","duyên nợ"],"tình đôi lứa": ["tình lang","người thương","uyên ương","tơ hồng","chung tình","thề nguyền"]},
 "gia đình": {"cha mẹ": ["cha mẹ","mẹ cha","mẹ hiền","phụ mẫu","song thân","mẫu thân","công cha","nghĩa mẹ","hiếu thảo"],"anh chị em": ["anh em","chị em","anh chị","em út","máu mủ","ruột thịt","đùm bọc","huynh đệ"],"ông bà": ["ông bà","bà ngoại","bà nội","ông ngoại","ông nội","cháu con"],"vợ chồng": ["vợ chồng","phu thê","chồng con","nghĩa vợ","nghĩa chồng"],"con cái": ["con thơ","ru con","con cái","nuôi con","bồng con"]},
 "thiên nhiên": {"mùa xuân": ["mùa xuân","xuân sang","hoa nở","đào mai","gió xuân","chim én"],"trăng thu": ["đêm thu","mùa thu","trăng thu","gió thu","trăng sáng","lá vàng","trăng mây"],"cảnh vật": ["núi non","dòng sông","mây trời","gió mát","rừng xanh","biển cả","suối reo","cỏ cây"]},
 "tình bạn": {"tri kỷ": ["tri kỷ","tri âm","bằng hữu","tình bạn","bạn hiền","bạn bè","bạn thân","đồng môn","bạn cũ"]},
 "đất nước": {"non sông": ["đất nước","non sông","giang sơn","nước nhà","tổ quốc","sơn hà","nước non"],"bảo vệ quê hương": ["chống giặc","vệ quốc","biên cương","xã tắc","quân binh"]},
 "cuộc sống": {"đời người": ["cuộc đời","cuộc sống","nhân sinh","đời người","kiếp người","năm tháng"],"lao động": ["cơm áo","sinh nhai","làm ăn","làm ruộng","vất vả","mưu sinh"]},
 "nỗi nhớ": {"hoài niệm": ["nỗi nhớ","nhớ thương","hoài niệm","nhớ nhà","bâng khuâng","kỷ niệm"],"chia xa": ["ly biệt","chia ly","xa nhà","xa cách","chờ mong"]},
 "đạo lý": {"ân nghĩa": ["nhân nghĩa","ân nghĩa","đạo lý","nghĩa nhân","lòng ngay","trung hiếu","đức hạnh"],"lòng nhân": ["phúc đức","từ bi","làm lành","ở hiền","đạo đức"]}
}
PARENTS=list(TAXONOMY)
SUBTOPICS=["khác"]+[f"{p}/{s}" for p,subs in TAXONOMY.items() for s in subs]
STAGES=["khác","hình ảnh","sự việc","cảm xúc","suy ngẫm"]
STAGE_TERMS={
 "hình ảnh":["trăng","gió","mây","hoa","sông","núi","bến","mưa","nắng","chim","cây","đồng"],
 "sự việc":["đi","về","gặp","đợi","chờ","làm","nuôi","gánh","dắt","qua"],
 "cảm xúc":["thương","nhớ","buồn","vui","sầu","tủi","mong","đau","mến","yêu"],
 "suy ngẫm":["nghĩ","ngẫm","nghĩa","ơn","đạo","hiếu","lòng","đời","kiếp"]
}
# Subtopic-specific anchors define content hints, not target text or generated lines.
PLANS={
 "gia đình/anh chị em":["mái nhà tuổi thơ","kỷ niệm cùng nhau, đùm bọc khi khó khăn","tình ruột thịt, thương yêu và sẻ chia","giữ nghĩa anh em dù xa cách"],
 "gia đình/cha mẹ":["mái nhà và bóng dáng cha mẹ","công lao nuôi dưỡng","biết ơn và thương nhớ","mong đáp đền công ơn"],
 "quê hương/nhớ quê":["dòng sông, mái nhà quê","kỷ niệm nơi quê cũ","nỗi nhớ khi xa quê","mong ngày trở về"],
 "thiên nhiên/mùa xuân":["hoa nở và gió xuân","cảnh vật đổi thay","niềm vui trước mùa mới","hy vọng ngày mai"],
 "tình bạn/tri kỷ":["kỷ niệm với bạn hiền","cùng chia sẻ vui buồn","trân trọng tình tri kỷ","giữ tình bạn lâu dài"],
 "tình yêu/xa cách":["kỷ niệm bên người thương","khoảng cách và chờ đợi","nỗi nhớ dịu dàng","hy vọng gặp lại"],
}
def norm(s): return " ".join(tokenize(s))
def contains(text, term): return f" {norm(term)} " in f" {norm(text)} "
def label(lines, prior=None, source_hint=None):
    text=" ".join(w for l in lines for w in l); hits={}
    for parent,subs in TAXONOMY.items():
        for sub,anchors in subs.items():
            found=[a for a in anchors if contains(text,a)]
            if found:hits[f"{parent}/{sub}"]=found
    scores=sorted(((len(v),k) for k,v in hits.items()),key=lambda x:(-x[0],x[1]))
    parent,sub,status="khác","khác","abstain"
    evidence=[]
    if scores and (len(scores)==1 or scores[0][0]>scores[1][0]):
        sub=scores[0][1];parent=sub.split("/")[0];status="weak_phrase";evidence=hits[sub]
    elif scores and len({k.split('/')[0] for n,k in scores if n==scores[0][0]})==1:
        parent=scores[0][1].split('/')[0];status="weak_parent";evidence=sorted({a for k,v in hits.items() if k.startswith(parent+'/') for a in v})
    elif source_hint in PARENTS and source_hint!="khác":
        parent=source_hint;status="weak_source_hint"
    elif not scores and prior and prior.get("status")=="weak_embedding" and prior.get("embedding_score",0)>=.45 and prior.get("embedding_margin",0)>=.08 and prior.get("embedding_proposed") in PARENTS:
        parent=prior["embedding_proposed"];status="weak_v2_embedding"
    stages=[]
    for l in lines:
        vals=sorted(((len(set(l)&set(terms)),stage) for stage,terms in STAGE_TERMS.items()),reverse=True)
        stages.append(vals[0][1] if vals[0][0]>0 and vals[0][0]>vals[1][0] else "khác")
    keywords=list(dict.fromkeys(evidence))[:4]
    return {"parent":parent,"subtopic":sub,"status":status,"evidence":evidence,"keywords":keywords,"stages":stages,"stage_status":"weak_lexical_unreviewed"}
def route(theme,parent=None,subtopic=None):
    if parent is not None and parent not in PARENTS:raise ValueError(f"Invalid topic: {parent}")
    if subtopic is not None and subtopic not in SUBTOPICS:raise ValueError(f"Invalid subtopic: {subtopic}")
    if subtopic and subtopic!="khác":
        p=subtopic.split("/")[0]
        if parent and parent not in (p,"khác"):raise ValueError("Topic/subtopic mismatch")
        return p,subtopic
    # Strong explicit family sibling terms override ambiguous generic topic routing only when no conflict.
    inferred=label([tokenize(theme)])
    if parent and inferred["parent"] not in (parent,"khác"):
        raise ValueError(f"Theme suggests {inferred['parent']!r}, conflicts with explicit {parent!r}; choose compatible topic.")
    p=parent or inferred["parent"]
    return p,inferred["subtopic"] if inferred["parent"]==p else "khác"
def content_plan(theme,parent,subtopic,keywords,n_lines):
    hints=PLANS.get(subtopic) or [f"hình ảnh cụ thể về {theme}",f"kỷ niệm hoặc sự việc về {theme}",f"cảm xúc về {theme}",f"suy ngẫm kết lại về {theme}"]
    stages=["hình ảnh","sự việc","cảm xúc","suy ngẫm"]
    words=[norm(k) for k in keywords if norm(k)]
    return [{"stage":stages[min(3,i*4//n_lines)],"intent":hints[min(3,i*4//n_lines)]+(f"; gợi ý {words[i%len(words)]}" if words else "")}
            for i in range(n_lines)]
def default_keywords(subtopic):
    if subtopic=="khác":return []
    p,s=subtopic.split("/")
    return TAXONOMY[p][s][:3]
