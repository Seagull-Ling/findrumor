from django.http import HttpResponse, JsonResponse, FileResponse
from django.shortcuts import render, redirect
from django.conf import settings
from datetime import datetime
import os
import re
import jieba
import pandas as pd
import numpy as np
import json
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from difflib import get_close_matches

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

global_model = None
global_tokenizer = None
global_vectorizer = None
global_is_trained = False
global_training_status = "idle"
global_training_metrics = {}

CONTENT_TYPES = {
    "健康": [
        "疫苗", "病毒", "疫情", "肺炎", "新冠", "确诊", "病例", "医院", "医生", "患者",
        "口罩", "核酸", "隔离", "治疗", "药物", "健康", "医疗", "诊所", "药房", "疾控",
        "预防", "感染", "发烧", "咳嗽", "症状", "检测", "抗体", "血清", "病房", "发热",
        "疫苗", "接种", "防疫", "消毒", "卫生", "医院", "诊所", "病情", "痊愈", "康复",
        "慢性病", "癌症", "心脏病", "糖尿病", "高血压", "中药", "西药", "输液", "手术"
    ],
    "政治": [
        "外交部", "总统", "总理", "部长", "政府", "国家", "政策", "外交", "政治", "选举",
        "党派", "议员", "国会", "法案", "法律", "法规", "行政", "立法", "司法", "主权",
        "领土", "国际", "合作", "抗议", "声明", "回应", "使馆", "大使", "制裁", "贸易战",
        "会晤", "访问", "峰会", "协议", "条约", "联合国", "世卫", "欧盟", "东盟", "G20",
        "腐败", "反腐", "官员", "干部", "领导", "班子", "会议", "讲话", "报告", "调研"
    ],
    "社会": [
        "小区", "居民", "社区", "街道", "派出所", "公安", "警察", "交警", "城管", "纠纷",
        "打架", "斗殴", "诈骗", "盗窃", "抢劫", "杀人", "火灾", "爆炸", "事故", "车祸",
        "跳楼", "自杀", "失踪", "寻人", "求助", "捐款", "爱心", "志愿者", "物业", "业主",
        "停水", "停电", "停气", "交通", "拥堵", "限行", "涨价", "降价", "促销", "优惠",
        "活动", "庆典", "节日", "放假", "加班", "工资", "福利", "社保", "公积金", "退休"
    ],
    "经济": [
        "股票", "股市", "基金", "债券", "期货", "外汇", "汇率", "人民币", "美元", "欧元",
        "银行", "贷款", "存款", "利息", "利率", "通胀", "通缩", "CPI", "GDP", "经济",
        "企业", "公司", "上市", "退市", "并购", "重组", "破产", "倒闭", "裁员", "招聘",
        "工资", "收入", "消费", "价格", "物价", "涨价", "降价", "促销", "打折", "优惠",
        "电商", "直播", "带货", "快递", "物流", "贸易", "出口", "进口", "关税", "制裁"
    ],
    "教育": [
        "学校", "学生", "老师", "教师", "校长", "班级", "课程", "课本", "教材", "作业",
        "考试", "高考", "中考", "考研", "留学", "毕业", "开学", "停课", "复学", "网课",
        "幼儿园", "小学", "中学", "初中", "高中", "大学", "学院", "职业学校", "培训机构",
        "成绩", "分数", "排名", "录取", "通知书", "学位", "学历", "证书", "文凭", "奖学金",
        "助学金", "助学贷款", "学费", "校服", "校车", "食堂", "宿舍", "家长会", "家访"
    ],
    "科技": [
        "科技", "技术", "人工智能", "AI", "大数据", "云计算", "区块链", "5G", "芯片", "半导体",
        "手机", "电脑", "平板", "软件", "APP", "应用", "系统", "Windows", "安卓", "iOS",
        "互联网", "网络", "网站", "电商", "直播", "短视频", "社交", "微信", "QQ", "微博",
        "航天", "卫星", "火箭", "空间站", "登月", "火星", "探测", "无人机", "机器人", "自动化",
        "新能源", "电动汽车", "电池", "太阳能", "风能", "核能", "环保", "碳中和", "碳达峰"
    ]
}

TYPE_KEYWORDS = {}
for typ, keywords in CONTENT_TYPES.items():
    for kw in keywords:
        TYPE_KEYWORDS[kw] = typ

def classify_content_type(title, content=""):
    text = title + " " + content
    text = text.lower()
    
    type_scores = defaultdict(int)
    
    for keyword, typ in TYPE_KEYWORDS.items():
        if keyword in text:
            type_scores[typ] += 1
    
    if type_scores:
        return max(type_scores.items(), key=lambda x: x[1])[0]
    
    return "社会"

def load_all_data():
    all_data = []
    data_dir = settings.BASE_DIR
    
    try:
        df1 = pd.read_csv(os.path.join(data_dir, "data1.csv"))
        for _, row in df1.iterrows():
            content = str(row.get('content', '')) if pd.notna(row.get('content')) else ""
            time_str = str(row.get('time', '')) if pd.notna(row.get('time')) else ""
            item = {
                'title': str(row['title']) if pd.notna(row['title']) else "",
                'state': str(row['state']) if pd.notna(row['state']) else "谣言",
                'time': time_str,
                'content': content,
                'source': 'data1'
            }
            item['content_type'] = classify_content_type(item['title'], item['content'])
            all_data.append(item)
    except Exception as e:
        print(f"Error loading data1.csv: {e}")
    
    try:
        df2 = pd.read_csv(os.path.join(data_dir, "data2.csv"))
        for _, row in df2.iterrows():
            item = {
                'title': str(row['title']) if pd.notna(row['title']) else "",
                'state': str(row['state']) if pd.notna(row['state']) else "事实",
                'time': "",
                'content': "",
                'source': 'data2'
            }
            item['content_type'] = classify_content_type(item['title'])
            all_data.append(item)
    except Exception as e:
        print(f"Error loading data2.csv: {e}")
    
    try:
        df3 = pd.read_csv(os.path.join(data_dir, "data3.csv"))
        for _, row in df3.iterrows():
            item = {
                'title': str(row['title']) if pd.notna(row['title']) else "",
                'state': str(row['state']) if pd.notna(row['state']) else "事实",
                'time': "",
                'content': "",
                'source': 'data3'
            }
            item['content_type'] = classify_content_type(item['title'])
            all_data.append(item)
    except Exception as e:
        print(f"Error loading data3.csv: {e}")
    
    return all_data

def extract_location(text):
    provinces = [
        "北京", "上海", "天津", "重庆", "河北", "山西", "辽宁", "吉林", "黑龙江",
        "江苏", "浙江", "安徽", "福建", "江西", "山东", "河南", "湖北", "湖南",
        "广东", "广西", "海南", "四川", "贵州", "云南", "陕西", "甘肃", "青海",
        "内蒙古", "新疆", "西藏", "宁夏", "香港", "澳门", "台湾"
    ]
    
    cities = [
        "广州", "深圳", "杭州", "南京", "苏州", "武汉", "成都", "西安", "重庆", "天津",
        "郑州", "长沙", "沈阳", "青岛", "宁波", "昆明", "大连", "厦门", "济南", "哈尔滨",
        "福州", "南昌", "合肥", "太原", "石家庄", "兰州", "贵阳", "南宁", "海口", "乌鲁木齐",
        "呼和浩特", "银川", "西宁", "拉萨", "长春", "无锡", "佛山", "东莞", "珠海", "中山",
        "惠州", "常州", "南通", "徐州", "温州", "绍兴", "台州", "金华", "嘉兴", "湖州",
        "合肥", "芜湖", "安庆", "马鞍山", "福州", "厦门", "泉州", "漳州", "南昌", "九江",
        "赣州", "济南", "青岛", "烟台", "潍坊", "郑州", "洛阳", "开封", "武汉", "宜昌", "襄阳",
        "长沙", "株洲", "湘潭", "广州", "深圳", "佛山", "东莞", "南宁", "桂林", "海口", "三亚",
        "成都", "绵阳", "德阳", "贵阳", "遵义", "昆明", "大理", "拉萨", "西安", "咸阳", "宝鸡",
        "兰州", "天水", "西宁", "银川", "乌鲁木齐", "呼和浩特", "包头", "鄂尔多斯", "沈阳", "大连",
        "鞍山", "长春", "吉林", "哈尔滨", "大庆", "齐齐哈尔", "北京", "上海", "天津", "重庆",
        "香港", "澳门", "台北", "高雄", "台中"
    ]
    
    for city in cities:
        if city in text:
            return city
    for province in provinces:
        if province in text:
            return province
    return "未知"

def index(request):
    return redirect("rumor/rumortitle/")

def showcontent(request):
    contentlist = {}
    if request.method == "GET":
        title = request.GET.get("param", None)
        if title:
            all_data = load_all_data()
            for item in all_data:
                if title == item['title']:
                    content = item['content']
                    if not content:
                        content = "暂无详细内容"
                    if "\u3000" in content:
                        content = content.replace("\u3000", "\n\t")
                    contentlist = {
                        "content": content,
                        "title": title,
                        "state": item['state'],
                        "time": item['time'],
                        "content_type": item['content_type']
                    }
                    break
    
    return render(request, "contentshow.html", {"contentresult": contentlist})

def match(request):
    datalist = []
    
    if request.method == "GET":
        rumortitle = request.GET.get("rumortitle", None)
        content_type_filter = request.GET.get("content_type", None)
        
        all_data = load_all_data()
        
        if rumortitle:
            search_history = request.session.get('search_history', [])
            if rumortitle in search_history:
                search_history.remove(rumortitle)
            search_history.insert(0, rumortitle)
            if len(search_history) > 10:
                search_history = search_history[:10]
            request.session['search_history'] = search_history
        
        filtered_data = all_data
        
        if content_type_filter:
            filtered_data = [item for item in filtered_data if item['content_type'] == content_type_filter]
        
        if rumortitle:
            rumortitle_cut = " ".join(jieba.cut(rumortitle))
            rumortitle_words = set(jieba.cut(rumortitle))
            
            matched = []
            for item in filtered_data:
                title_words = set(jieba.cut(item['title']))
                if rumortitle_words & title_words:
                    matched.append(item)
            
            datalist = matched
        else:
            datalist = filtered_data[:50]
    
    search_history = request.session.get('search_history', [])
    
    return render(request, "rumor.html", {
        "data": datalist,
        "search_history": search_history,
        "content_types": list(CONTENT_TYPES.keys())
    })

def search_suggestions(request):
    if request.method == "GET":
        query = request.GET.get("q", "")
        
        if not query:
            return JsonResponse({"suggestions": [], "corrections": []})
        
        all_data = load_all_data()
        titles = [item['title'] for item in all_data]
        
        suggestions = []
        query_cut = " ".join(jieba.cut(query))
        query_words = set(jieba.cut(query))
        
        for item in all_data:
            title = item['title']
            title_lower = title.lower()
            query_lower = query.lower()
            
            if query_lower in title_lower:
                suggestions.append({
                    "title": title,
                    "state": item['state'],
                    "content_type": item['content_type'],
                    "match_type": "contains"
                })
            else:
                title_words = set(jieba.cut(title))
                common_words = query_words & title_words
                if common_words:
                    suggestions.append({
                        "title": title,
                        "state": item['state'],
                        "content_type": item['content_type'],
                        "match_type": "partial",
                        "score": len(common_words)
                    })
        
        suggestions = sorted(suggestions, key=lambda x: (0 if x['match_type'] == 'contains' else 1, -x.get('score', 0)))
        suggestions = suggestions[:10]
        
        corrections = []
        if query and len(query) >= 2:
            all_titles_set = set(titles)
            all_title_words = set()
            for item in all_data:
                for word in jieba.cut(item['title']):
                    if len(word) >= 2:
                        all_title_words.add(word)
            
            close_matches = get_close_matches(query, list(all_title_words), n=5, cutoff=0.6)
            if close_matches:
                corrections = [{"original": query, "suggested": match} for match in close_matches]
        
        return JsonResponse({
            "suggestions": suggestions,
            "corrections": corrections
        })
    
    return JsonResponse({"error": "Method not allowed"}, status=405)

def search_history_api(request):
    if request.method == "GET":
        history = request.session.get('search_history', [])
        return JsonResponse({"history": history})
    elif request.method == "POST":
        action = request.POST.get("action", "")
        if action == "clear":
            request.session['search_history'] = []
            return JsonResponse({"status": "cleared"})
    return JsonResponse({"error": "Invalid request"}, status=400)

def dashboard_data(request):
    all_data = load_all_data()
    
    time_trend = defaultdict(int)
    type_distribution = defaultdict(int)
    location_distribution = defaultdict(int)
    
    for item in all_data:
        if item['time']:
            try:
                date_obj = datetime.strptime(item['time'], "%Y-%m-%d")
                month_key = date_obj.strftime("%Y-%m")
                time_trend[month_key] += 1
            except:
                pass
        
        type_distribution[item['content_type']] += 1
        
        location = extract_location(item['title'] + " " + item.get('content', ''))
        if location != "未知":
            location_distribution[location] += 1
    
    time_trend_sorted = sorted(time_trend.items(), key=lambda x: x[0])
    time_labels = [x[0] for x in time_trend_sorted]
    time_values = [x[1] for x in time_trend_sorted]
    
    type_data = [{"name": k, "value": v} for k, v in type_distribution.items()]
    
    location_data = [{"name": k, "value": v} for k, v in sorted(location_distribution.items(), key=lambda x: -x[1])[:20]]
    
    network_nodes = []
    network_links = []
    
    keywords = defaultdict(list)
    for idx, item in enumerate(all_data):
        for word in jieba.cut(item['title']):
            if len(word) >= 2:
                keywords[word].append(idx)
    
    for word, indices in keywords.items():
        if len(indices) >= 2:
            node_exists = False
            for n in network_nodes:
                if n.get('id') == word:
                    node_exists = True
                    break
            if not node_exists:
                network_nodes.append({
                    "id": str(word),
                    "name": str(word),
                    "group": "keyword",
                    "value": len(indices)
                })
    
    for item in all_data[:30]:
        title_short = str(item['title'][:20])
        network_nodes.append({
            "id": title_short,
            "name": title_short,
            "group": item['content_type'],
            "value": 1
        })
    
    for node in network_nodes:
        if 'id' not in node:
            node['id'] = node.get('name', 'unknown')
        if 'name' not in node:
            node['name'] = node.get('id', 'unknown')
        if 'value' not in node:
            node['value'] = 1
        if 'group' not in node:
            node['group'] = 'keyword'
    
    state_count = defaultdict(int)
    for item in all_data:
        state = item['state']
        if state in ["误区", "辟谣"]:
            state = "谣言"
        state_count[state] += 1
    
    return JsonResponse({
        "time_trend": {
            "labels": time_labels,
            "values": time_values
        },
        "type_distribution": type_data,
        "location_distribution": location_data,
        "network": {
            "nodes": network_nodes[:50],
            "links": network_links
        },
        "summary": {
            "total_count": len(all_data),
            "rumor_count": state_count.get("谣言", 0),
            "fact_count": state_count.get("事实", 0),
            "types": list(CONTENT_TYPES.keys())
        }
    })

def dashboard(request):
    return render(request, "dashboard.html")

def train_model(request):
    global global_model, global_tokenizer, global_vectorizer, global_is_trained
    global global_training_status, global_training_metrics
    
    if request.method == "POST":
        action = request.POST.get("action", "")
        
        if action == "start":
            train_size = float(request.POST.get("train_size", 0.75))
            test_size = float(request.POST.get("test_size", 0.25))
            
            global_training_status = "training"
            
            try:
                all_data = load_all_data()
                
                texts = []
                labels = []
                for item in all_data:
                    state = item['state']
                    if state in ["误区", "辟谣"]:
                        state = "谣言"
                    if state in ["谣言", "事实"]:
                        text = item['title'] + " " + item.get('content', '')
                        text_clean = re.sub(r'[0-9]+', "", text)
                        text_clean = re.sub(r'[a-zA-Z]+', "", text_clean)
                        if "？" in text_clean:
                            text_clean = text_clean.replace("？", "")
                        text_final = " ".join(jieba.cut(text_clean))
                        texts.append(text_final)
                        labels.append(1 if state == "谣言" else 0)
                
                if len(texts) < 10:
                    global_training_status = "error"
                    global_training_metrics = {"error": "训练数据不足"}
                    return JsonResponse({"status": "error", "message": "训练数据不足"})
                
                X_train, X_test, y_train, y_test = train_test_split(
                    texts, labels, 
                    train_size=train_size, 
                    test_size=test_size, 
                    random_state=42
                )
                
                vectorizer = TfidfVectorizer(max_features=1000)
                X_train_vec = vectorizer.fit_transform(X_train)
                X_test_vec = vectorizer.transform(X_test)
                
                model = LogisticRegression(max_iter=1000)
                model.fit(X_train_vec, y_train)
                
                y_pred = model.predict(X_test_vec)
                accuracy = accuracy_score(y_test, y_pred)
                
                global_model = model
                global_vectorizer = vectorizer
                global_is_trained = True
                global_training_status = "completed"
                
                global_training_metrics = {
                    "accuracy": float(accuracy),
                    "train_samples": len(X_train),
                    "test_samples": len(X_test),
                    "model_type": "LogisticRegression",
                    "train_size_ratio": train_size,
                    "test_size_ratio": test_size,
                    "feature_count": X_train_vec.shape[1]
                }
                
                return JsonResponse({
                    "status": "completed",
                    "metrics": global_training_metrics
                })
                
            except Exception as e:
                global_training_status = "error"
                global_training_metrics = {"error": str(e)}
                return JsonResponse({"status": "error", "message": str(e)})
        
        elif action == "status":
            return JsonResponse({
                "status": global_training_status,
                "metrics": global_training_metrics if global_training_status == "completed" else {},
                "is_trained": global_is_trained
            })
        
        elif action == "reset":
            global_model = None
            global_vectorizer = None
            global_is_trained = False
            global_training_status = "idle"
            global_training_metrics = {}
            return JsonResponse({"status": "idle"})
    
    return render(request, "train.html", {
        "is_trained": global_is_trained,
        "training_status": global_training_status,
        "metrics": global_training_metrics
    })

def judge(request):
    global global_model, global_vectorizer, global_is_trained
    
    titleresult = {}
    model_info = {}
    
    if request.method == "GET":
        title = request.GET.get("news", None)
        if title:
            if global_is_trained and global_model and global_vectorizer:
                text_clean = re.sub(r'[0-9]+', "", title)
                text_clean = re.sub(r'[a-zA-Z]+', "", text_clean)
                if "？" in text_clean:
                    text_clean = text_clean.replace("？", "")
                text_final = " ".join(jieba.cut(text_clean))
                
                X_vec = global_vectorizer.transform([text_final])
                prediction = global_model.predict(X_vec)
                probability = global_model.predict_proba(X_vec)[0]
                
                if prediction[0] == 1:
                    result_type = "谣言"
                    confidence = float(probability[1])
                else:
                    result_type = "事实"
                    confidence = float(probability[0])
                
                model_info = {
                    "used_model": "LogisticRegression (训练过的模型)",
                    "confidence": round(confidence * 100, 2)
                }
            else:
                text_clean = re.sub(r'[0-9]+', "", title)
                text_clean = re.sub(r'[a-zA-Z]+', "", text_clean)
                if "？" in text_clean:
                    text_clean = text_clean.replace("？", "")
                text_final = " ".join(jieba.cut(text_clean))
                
                all_data = load_all_data()
                rumor_words = set()
                fact_words = set()
                
                for item in all_data[:100]:
                    state = item['state']
                    if state in ["误区", "辟谣"]:
                        state = "谣言"
                    words = set(jieba.cut(item['title']))
                    if state == "谣言":
                        rumor_words.update(words)
                    elif state == "事实":
                        fact_words.update(words)
                
                input_words = set(jieba.cut(text_final))
                
                rumor_score = len(input_words & rumor_words)
                fact_score = len(input_words & fact_words)
                
                if rumor_score > fact_score:
                    result_type = "谣言"
                elif fact_score > rumor_score:
                    result_type = "事实"
                else:
                    if "？" in title or "?" in title:
                        result_type = "谣言"
                    else:
                        result_type = "事实"
                
                total = rumor_score + fact_score
                confidence = (max(rumor_score, fact_score) / total * 100) if total > 0 else 50
                
                model_info = {
                    "used_model": "关键词匹配 (未训练，使用回退模型)",
                    "confidence": round(confidence, 2)
                }
            
            titleresult = {"title": result_type}
    
    return render(request, "rumor.html", {
        "result": titleresult,
        "model_info": model_info,
        "search_history": request.session.get('search_history', []),
        "content_types": list(CONTENT_TYPES.keys())
    })
