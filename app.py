
from flask import Flask, render_template_string, request, jsonify
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

app = Flask(__name__)

# ==========================================
# 1. DATASET ЖӘНЕ MACHINE LEARNING MODEL
# ==========================================

np.random.seed(42)
n = 300

data = pd.DataFrame({
    "attendance": np.random.randint(40, 101, n),
    "study_hours": np.round(np.random.uniform(0.5, 10, n), 1),
    "test_score": np.random.randint(30, 101, n)
})

z = (
    -7 + 0.035 * data["attendance"]
    + 0.35 * data["study_hours"]
    + 0.055 * data["test_score"]
    + np.random.normal(0, 0.75, n)
)

prob = 1 / (1 + np.exp(-z))
data["result"] = np.random.binomial(1, prob)

X = data[["attendance", "study_hours", "test_score"]]
y = data["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)
precision = precision_score(y_test, pred, zero_division=0)
recall = recall_score(y_test, pred, zero_division=0)
f1 = f1_score(y_test, pred, zero_division=0)
cm = confusion_matrix(y_test, pred)

print("Модель оқытылды!")
print("Accuracy:", round(accuracy, 3))
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1-score:", round(f1, 3))


# ==========================================
# 2. HTML + CSS + JAVASCRIPT
# ==========================================

HTML = """
<!DOCTYPE html>
<html lang="kk">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>EduPredict - AI Education</title>

<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

<style>
* {
    box-sizing: border-box;
    scroll-behavior: smooth;
}

body {
    margin: 0;
    font-family: Arial, sans-serif;
    background: #f4f7fc;
    color: #17243b;
}

header {
    background: #101d38;
    color: white;
    padding: 18px 6%;
    display: flex;
    justify-content: space-between;
    align-items: center;
    position: sticky;
    top: 0;
    z-index: 100;
}

.logo {
    font-size: 25px;
    font-weight: bold;
    color: #65a9ff;
}

nav {
    display: flex;
    flex-wrap: wrap;
    gap: 17px;
}

nav a {
    color: white;
    text-decoration: none;
    font-size: 13px;
}

nav a:hover {
    color: #65a9ff;
}

.hero {
    background: linear-gradient(120deg, #101d38, #254c83);
    color: white;
    padding: 85px 8%;
}

.hero h1 {
    font-size: 45px;
    max-width: 700px;
}

.hero p {
    font-size: 17px;
    color: #d0def2;
    max-width: 650px;
    line-height: 1.8;
}

button, .main-button {
    background: #27815e;
    color: white;
    padding: 14px 25px;
    border: none;
    border-radius: 9px;
    cursor: pointer;
    font-size: 15px;
    text-decoration: none;
    display: inline-block;
}

button:hover, .main-button:hover {
    background: #1e684b;
}

.container {
    width: 90%;
    max-width: 1150px;
    margin: auto;
}

section {
    padding: 55px 0;
}

h2 {
    font-size: 30px;
    color: #142747;
}

.subtitle {
    color: #718096;
    line-height: 1.7;
}

.cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 18px;
    margin-top: 25px;
}

.card {
    background: white;
    border-radius: 13px;
    padding: 23px;
    box-shadow: 0 4px 18px #182e5010;
    border: 1px solid #e8edf5;
}

.card h3 {
    color: #285b9c;
}

.card p {
    color: #68758a;
    font-size: 14px;
    line-height: 1.8;
}

.topic {
    background: white;
    border-radius: 13px;
    padding: 25px;
    margin: 17px 0;
    border: 1px solid #e4eaf2;
}

.topic h3 {
    color: #235a98;
}

.topic p {
    line-height: 1.8;
    color: #536176;
}

table {
    width: 100%;
    border-collapse: collapse;
    background: white;
    margin-top: 20px;
}

td, th {
    padding: 13px;
    border: 1px solid #e3e9f1;
    text-align: left;
    font-size: 13px;
}

th {
    background: #eaf1fc;
}

.dark-section {
    background: #101d38;
    color: white;
}

.dark-section h2 {
    color: white;
}

.dark-section .card {
    background: #1d3152;
    border: 1px solid #30466b;
    color: white;
}

.dark-section .card p {
    color: #c2d0e5;
}

.predictor {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 22px;
}

.form-card, .result-card {
    background: white;
    padding: 30px;
    border-radius: 15px;
    box-shadow: 0 5px 20px #14274712;
}

label {
    display: block;
    margin-top: 23px;
    margin-bottom: 9px;
    font-weight: bold;
}

input[type=range] {
    width: 100%;
    accent-color: #27815e;
    cursor: pointer;
}

.value {
    color: #27815e;
    float: right;
}

.predict-btn {
    width: 100%;
    margin-top: 30px;
}

.result {
    text-align: center;
    padding: 25px 5px;
}

.result h3 {
    color: #27815e;
    font-size: 23px;
}

.result-number {
    font-size: 38px;
    color: #27815e;
    font-weight: bold;
}

.metric {
    font-size: 25px;
    font-weight: bold;
    color: #27815e;
}

.metric-card {
    background: white;
    border-radius: 12px;
    padding: 22px;
    border: 1px solid #e6ebf2;
}

.metric-card p {
    color: #778399;
}

#resultBox {
    display: none;
}

.chart-box {
    background: white;
    padding: 25px;
    border-radius: 14px;
    margin-top: 25px;
}

footer {
    background: #101d38;
    color: #c3d0e4;
    padding: 30px;
    text-align: center;
}

a.source {
    color: #2868b5;
}

@media(max-width: 750px) {
    header {
        flex-direction: column;
        gap: 15px;
    }

    nav {
        justify-content: center;
    }

    .hero h1 {
        font-size: 32px;
    }

    .predictor {
        grid-template-columns: 1fr;
    }

    h2 {
        font-size: 25px;
    }
}
</style>
</head>

<body>

<header>
    <div class="logo">✦ EduPredict</div>
    <nav>
        <a href="#home">Басты бет</a>
        <a href="#theory">Теория</a>
        <a href="#ml">Machine Learning</a>
        <a href="#technologies">Технологиялар</a>
        <a href="#practice">Практика</a>
        <a href="#results">Нәтижелер</a>
        <a href="#references">Әдебиеттер</a>
    </nav>
</header>

<!-- HOME -->

<div class="hero" id="home">
    <div class="container">
        <h1>Жасанды интеллект және білім беру</h1>

        <p>
        Студенттердің оқу үлгерімін машиналық оқыту
        негізінде болжау жүйесі.
        Бұл жоба жасанды интеллект технологияларын
        білім беру саласында қолдануды зерттейді.
        </p>

        <a class="main-button" href="#practice">
            Болжауды бастау →
        </a>
    </div>
</div>

<section>
<div class="container">
    <h2>EduPredict жобасы</h2>
    <p class="subtitle">
        Жобаның мақсаты — студенттердің оқу көрсеткіштерін
        талдау және машиналық оқыту арқылы емтихан нәтижесін болжау.
    </p>

    <div class="cards">
        <div class="card">
            <h3>10 тақырып</h3>
            <p>Жасанды интеллект туралы теориялық бөлім.</p>
        </div>
        <div class="card">
            <h3>Machine Learning</h3>
            <p>Машиналық оқыту алгоритмдері.</p>
        </div>
        <div class="card">
            <h3>AI Prediction</h3>
            <p>Студент үлгерімін болжау жүйесі.</p>
        </div>
        <div class="card">
            <h3>Python</h3>
            <p>Нақты машиналық оқыту моделі.</p>
        </div>
    </div>
</div>
</section>

<!-- THEORY -->

<section id="theory">
<div class="container">
    <h2>Теориялық бөлім</h2>
    <p class="subtitle">
        Жасанды интеллекттің негізгі бағыттары мен
        заманауи технологиялары.
    </p>

    <div class="topic">
        <h3>1. Жасанды интеллект ұғымы және негізгі бағыттары</h3>
        <p>
        Жасанды интеллект (Artificial Intelligence) —
        компьютерлік жүйелердің адамның интеллектуалдық
        қабілеттерін қажет ететін тапсырмаларды орындау
        мүмкіндігі. Негізгі бағыттары: Machine Learning,
        Deep Learning, Computer Vision, Natural Language
        Processing және робототехника.
        </p>
    </div>

    <div class="topic">
        <h3>2. Дәстүрлі және заманауи ЖИ тәсілдері</h3>
        <p>
        Дәстүрлі тәсілдер алдын ала жазылған ережелер мен
        логикаға негізделеді. Заманауи тәсілдер үлкен
        деректерді пайдаланып, заңдылықтарды автоматты
        түрде үйренеді. Мысалы, сараптамалық жүйелер,
        нейрондық желілер және генеративті модельдер.
        </p>
    </div>

    <div class="topic" id="ml">
        <h3>3. Машиналық оқыту және оның түрлері</h3>
        <p>
        Machine Learning — компьютердің деректерден
        үйреніп, жаңа мәліметтер бойынша болжам жасау
        әдісі.
        </p>
        <p>
        Негізгі түрлері:
        <br>• Supervised Learning — бақыланатын оқыту.
        <br>• Unsupervised Learning — бақыланбайтын оқыту.
        <br>• Reinforcement Learning — күшейту арқылы оқыту.
        </p>
    </div>

    <div class="topic">
        <h3>4. Deep Learning және нейрондық желілер</h3>
        <p>
        Deep Learning — бірнеше қабаттан тұратын
        жасанды нейрондық желілерге негізделген оқыту әдісі.
        Нейрондық желілер ақпаратты кіріс, жасырын және
        шығыс қабаттары арқылы өңдейді. Олар суреттерді,
        мәтіндерді және күрделі деректерді талдауда қолданылады.
        </p>
    </div>

    <div class="topic">
        <h3>5. Генеративті ЖИ және үлкен тілдік модельдер</h3>
        <p>
        Generative AI — жаңа мәтін, сурет, дыбыс және
        бағдарламалық код жасай алатын жасанды интеллект
        технологиясы. LLM (Large Language Models) үлкен
        мәтіндік деректер арқылы оқытылады. Мысалы,
        ChatGPT мәтінді талдау және генерациялау үшін қолданылады.
        </p>
    </div>

    <div class="topic">
        <h3>6. ЖИ жүйелеріндегі деректердің рөлі</h3>
        <p>
        Деректер — машиналық оқытудың негізгі ресурсы.
        Деректердің сапасы модельдің нәтижесіне әсер етеді.
        Деректерді жинау, тазалау, өңдеу және оқыту мен
        тестілеу жиындарына бөлу қажет.
        </p>
    </div>

    <div class="topic">
        <h3>7. Алгоритмдердің рөлі және таңдау критерийлері</h3>
        <p>
        Алгоритм деректерден заңдылықтарды үйренуге
        көмектеседі. Алгоритмді таңдау кезінде деректердің
        көлемі, міндеттің түрі, дәлдік, жылдамдық және
        есептеу ресурстары ескеріледі.
        Logistic Regression, Decision Tree және Random Forest
        кең таралған алгоритмдерге жатады.
        </p>
    </div>

    <div class="topic">
        <h3>8. Модельдерді оқыту, тестілеу және бағалау</h3>
        <p>
        Оқыту кезінде модель деректерден үйренеді.
        Тестілеу кезінде бұрын көрмеген деректердегі
        нәтижесі тексеріледі. Негізгі метрикалар:
        Accuracy, Precision, Recall және F1-score.
        </p>
    </div>

    <div class="topic">
        <h3>9. Бағдарламалау тілдері мен кітапханалар</h3>
        <p>
        Python — машиналық оқытуда кең қолданылатын тіл.
        Scikit-learn классикалық алгоритмдерге,
        TensorFlow және PyTorch нейрондық желілерге
        арналған. NumPy және Pandas деректерді өңдеуге
        көмектеседі.
        </p>
    </div>

    <div class="topic">
        <h3>10. ЖИ тиімділігін оңтайландыру</h3>
        <p>
        Оңтайландыру модельдің жұмыс уақытын және
        ресурстарды пайдалануын жақсартады. Негізгі
        әдістер: деректерді азайту, векторлау,
        гиперпараметрлерді баптау және тиімді алгоритм
        таңдау. Сонымен қатар қауіпсіздік пен деректер
        құпиялылығы маңызды.
        </p>
    </div>
</div>
</section>

<!-- TECHNOLOGIES -->

<section class="dark-section" id="technologies">
<div class="container">
    <h2>Қолданылатын технологиялар</h2>

    <div class="cards">
        <div class="card">
            <h3>Python</h3>
            <p>Негізгі бағдарламалау тілі.</p>
        </div>
        <div class="card">
            <h3>Scikit-learn</h3>
            <p>Машиналық оқыту және Logistic Regression.</p>
        </div>
        <div class="card">
            <h3>TensorFlow</h3>
            <p>Терең оқыту кітапханасы.</p>
        </div>
        <div class="card">
            <h3>PyTorch</h3>
            <p>Нейрондық желілерді әзірлеу.</p>
        </div>
        <div class="card">
            <h3>Flask</h3>
            <p>Python веб-фреймворкі.</p>
        </div>
        <div class="card">
            <h3>HTML / CSS / JS</h3>
            <p>Сайттың интерфейсі.</p>
        </div>
    </div>
</div>
</section>

<!-- PRACTICE -->

<section id="practice">
<div class="container">
    <h2>Student Performance Predictor</h2>
    <p class="subtitle">
        Студенттің оқу көрсеткіштерін енгізіп,
        емтихан нәтижесін болжаңыз.
    </p>

    <div class="predictor">

        <div class="form-card">
            <h3>Студент көрсеткіштерін енгізу</h3>

            <form id="predictionForm">

                <label>
                    Сабаққа қатысу (%)
                    <span class="value" id="aValue">85%</span>
                </label>
                <input type="range" id="attendance"
                       min="0" max="100" value="85">

                <label>
                    Күніне оқу уақыты (сағат)
                    <span class="value" id="hValue">4</span>
                </label>
                <input type="range" id="hours"
                       min="0" max="24" step="0.5" value="4">

                <label>
                    Тест нәтижесі (балл)
                    <span class="value" id="sValue">78</span>
                </label>
                <input type="range" id="score"
                       min="0" max="100" value="78">

                <button class="predict-btn" type="submit">
                    Нәтижені болжау →
                </button>

            </form>
        </div>

        <div class="result-card">
            <h3>Болжам нәтижесі</h3>

            <div class="result" id="emptyResult">
                <p>Көрсеткіштерді енгізіп, болжау батырмасын басыңыз.</p>
            </div>

            <div class="result" id="resultBox">
                <h3 id="predictionTitle"></h3>
                <div class="result-number" id="probability"></div>
                <p id="predictionMessage"></p>
            </div>
        </div>

    </div>
</div>
</section>

<!-- RESULTS -->

<section id="results">
<div class="container">
    <h2>Модельдің бағалау нәтижелері</h2>
    <p class="subtitle">
        Logistic Regression моделінің тест жиынындағы
        нақты есептелген көрсеткіштері.
    </p>

    <div class="cards">
        <div class="metric-card">
            <p>Accuracy</p>
            <div class="metric">{{ accuracy }}%</div>
        </div>
        <div class="metric-card">
            <p>Precision</p>
            <div class="metric">{{ precision }}%</div>
        </div>
        <div class="metric-card">
            <p>Recall</p>
            <div class="metric">{{ recall }}%</div>
        </div>
        <div class="metric-card">
            <p>F1-score</p>
            <div class="metric">{{ f1 }}%</div>
        </div>
    </div>

    <div class="chart-box">
        <h3>Confusion Matrix</h3>
        <table>
            <tr>
                <th>Нақты / Болжам</th>
                <th>Өтпейді</th>
                <th>Өтеді</th>
            </tr>
            <tr>
                <td>Өтпейді</td>
                <td>{{ cm[0][0] }}</td>
                <td>{{ cm[0][1] }}</td>
            </tr>
            <tr>
                <td>Өтеді</td>
                <td>{{ cm[1][0] }}</td>
                <td>{{ cm[1][1] }}</td>
            </tr>
        </table>
    </div>

    <div class="chart-box">
        <h3>Бағалау метрикаларының диаграммасы</h3>
        <canvas id="metricsChart"></canvas>
    </div>
</div>
</section>

<!-- CONCLUSION -->

<section>
<div class="container">
    <h2>Қорытынды</h2>
    <div class="topic">
        <p>
        Бұл жобада жасанды интеллекттің білім беру саласында
        қолданылуы зерттелді. Студенттердің сабаққа қатысуы,
        оқу уақыты және тест нәтижесі негізінде
        Logistic Regression моделі құрылды.
        Модель оқыту және тестілеу кезеңдерінен өтті.
        Оның сапасы Accuracy, Precision, Recall және
        F1-score көрсеткіштері арқылы бағаланды.
        Нәтижесінде машиналық оқытудың студенттердің
        оқу үлгерімін болжауда қолданылу мүмкіндігі көрсетілді.
        </p>
    </div>
</div>
</section>

<!-- REFERENCES -->

<section id="references">
<div class="container">
    <h2>Пайдаланылған әдебиеттер</h2>
    <div class="topic">
        <p>1. Russell S., Norvig P. Artificial Intelligence: A Modern Approach. 2021.</p>
        <p>2. Mitchell T. Machine Learning. McGraw-Hill, 1997.</p>
        <p>3. Goodfellow I. Deep Learning. MIT Press, 2016.
        <a class="source" href="https://www.deeplearningbook.org/" target="_blank">Сілтеме</a></p>
        <p>4. Scikit-learn Documentation.
        <a class="source" href="https://scikit-learn.org/" target="_blank">Сілтеме</a></p>
        <p>5. TensorFlow Documentation.
        <a class="source" href="https://www.tensorflow.org/" target="_blank">Сілтеме</a></p>
        <p>6. PyTorch Documentation.
        <a class="source" href="https://pytorch.org/" target="_blank">Сілтеме</a></p>
        <p>7. Vaswani A. et al. Attention Is All You Need, 2017.
        <a class="source" href="https://arxiv.org/abs/1706.03762" target="_blank">Сілтеме</a></p>
    </div>
</div>
</section>

<footer>
    <h3>✦ EduPredict</h3>
    <p>Student Performance Predictor | СӨЖ-1</p>
    <p>Artificial Intelligence in Education</p>
</footer>

<script>
// Range мәндерін көрсету

const attendance = document.getElementById("attendance");
const hours = document.getElementById("hours");
const score = document.getElementById("score");

attendance.oninput = () => {
    document.getElementById("aValue").innerText =
        attendance.value + "%";
};

hours.oninput = () => {
    document.getElementById("hValue").innerText =
        hours.value;
};

score.oninput = () => {
    document.getElementById("sValue").innerText =
        score.value;
};


// Python серверінен болжам алу

document.getElementById("predictionForm")
.addEventListener("submit", async function(e) {

    e.preventDefault();

    const response = await fetch("/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            attendance: attendance.value,
            study_hours: hours.value,
            test_score: score.value
        })
    });

    const result = await response.json();

    if (!response.ok) {
        alert(result.error);
        return;
    }

    document.getElementById("emptyResult").style.display = "none";
    document.getElementById("resultBox").style.display = "block";

    document.getElementById("predictionTitle").innerText =
        result.prediction === 1
        ? "Емтиханнан өтеді"
        : "Қосымша дайындық қажет";

    document.getElementById("probability").innerText =
        result.probability + "%";

    document.getElementById("predictionMessage").innerText =
        result.message;
});


// Метрикалар диаграммасы

new Chart(document.getElementById("metricsChart"), {
    type: "bar",
    data: {
        labels: ["Accuracy", "Precision", "Recall", "F1-score"],
        datasets: [{
            label: "Модель сапасы (%)",
            data: [
                {{ accuracy }},
                {{ precision }},
                {{ recall }},
                {{ f1 }}
            ],
            backgroundColor: [
                "#285b9c", "#27815e",
                "#5796d5", "#65b995"
            ],
            borderRadius: 7
        }]
    },
    options: {
        responsive: true,
        scales: {
            y: {
                beginAtZero: true,
                max: 100
            }
        }
    }
});
</script>

</body>
</html>
"""


# ==========================================
# 3. FLASK ROUTES
# ==========================================

@app.route("/")
def home():
    return render_template_string(
        HTML,
        accuracy=round(accuracy * 100, 2),
        precision=round(precision * 100, 2),
        recall=round(recall * 100, 2),
        f1=round(f1 * 100, 2),
        cm=cm
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        a = float(data["attendance"])
        h = float(data["study_hours"])
        s = float(data["test_score"])

        if not 0 <= a <= 100:
            return jsonify({"error": "Қатысу 0-100 аралығында болуы керек."}), 400

        if not 0 <= h <= 24:
            return jsonify({"error": "Оқу уақыты 0-24 аралығында болуы керек."}), 400

        if not 0 <= s <= 100:
            return jsonify({"error": "Тест нәтижесі 0-100 аралығында болуы керек."}), 400

        student = pd.DataFrame([{
            "attendance": a,
            "study_hours": h,
            "test_score": s
        }])

        prediction = int(model.predict(student)[0])
        probability = float(model.predict_proba(student)[0][1]) * 100

        if prediction == 1:
            title = "Емтиханнан өтеді"
            message = "Модель студенттің емтиханнан өтуін болжайды."
        else:
            title = "Қосымша дайындық қажет"
            message = "Модель студентке қосымша дайындық қажет деп болжайды."

        return jsonify({
            "prediction": prediction,
            "probability": round(probability, 2),
            "title": title,
            "message": message
        })

    except (ValueError, TypeError, KeyError):
        return jsonify({"error": "Деректерді дұрыс енгізіңіз."}), 400


if __name__ == "__main__":
    app.run(debug=True)
