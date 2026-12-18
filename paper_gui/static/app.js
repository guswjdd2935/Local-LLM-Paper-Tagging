const $ = (id) => document.getElementById(id);
const fields = {
  title: "국문 제목",
  title_eng: "영문 제목",
  abstract: "국문 초록",
  abstract_eng: "영문 초록",
};
const levels = ["대분류", "중분류", "소분류", "세분류"];
const initial = $("empty").innerHTML;
let controller, copyText;
async function statusCheck() {
  try {
    const { device, model } = await (await fetch("api/status")).json();
    $("modelName").textContent = model || "BGE-small-en-v1.5";
    $("status").textContent = device + " 연결됨";
    $("status").classList.add("on");
  } catch {
    $("status").textContent = "연결 끊김";
    $("status").classList.remove("on");
  }
}
statusCheck();
clearResult();
$("guide").onclick = () => document.querySelector("dialog").showModal();
function clearResult() {
  controller?.abort();
  $("submit").disabled = false;
  $("count_eng").textContent = $("abstract_eng").value.length.toLocaleString("en-US") + " / 10,000";
  $("count").textContent = $("abstract").value.length.toLocaleString("en-US") + " / 10,000";
  $("error").textContent = "";
  $("results").hidden = $("copy").hidden = true;
  $("results").replaceChildren();
  $("empty").hidden = false;
  $("empty").innerHTML = initial;
  $("copy").textContent = "결과 복사";
}
const examples = [
  {
    topic: "의료 영상 분석",
    title: "딥러닝을 활용한 당뇨망막병증 자동 검출",
    title_eng: "Deep Learning for Automated Detection of Diabetic Retinopathy",
    abstract:
      "안저 사진에서 당뇨망막병증을 검출하기 위해 합성곱 신경망을 학습했다. 안과 전문의가 독립적으로 각 영상을 판독하고 외부 임상 영상으로 선별 검사 성능을 평가했다.",
    abstract_eng:
      "We trained a convolutional neural network to detect diabetic retinopathy in retinal fundus photographs. Ophthalmologists independently graded each image. We evaluated screening performance on an external set of clinical images.",
  },
  {
    topic: "배터리 열화 예측",
    title: "충전 전압 곡선을 이용한 리튬 이온 전지의 수명 예측",
    title_eng: "Predicting Lithium-Ion Battery Life from Charging Voltage Curves",
    abstract:
      "서로 다른 온도에서 리튬 이온 전지를 반복 충전하고 방전했다. 초기 충전 전압 곡선에서 추출한 특징을 이용해 용량이 초기값의 80%로 감소하는 시점을 추정했다.",
    abstract_eng:
      "We cycled lithium-ion cells at different temperatures. Features extracted from early charging voltage curves were used to estimate when cell capacity would fall to 80% of its initial value.",
  },
  {
    topic: "도시 열섬과 녹지",
    title: "도시 공원의 수목 피복률과 여름철 지표면 온도의 관계",
    title_eng: "Tree Canopy Cover and Summer Land Surface Temperature in Urban Parks",
    abstract:
      "위성 열적외선 영상과 수목 지도를 이용해 도시 공원과 주변 주거지의 여름철 지표면 온도를 비교했다. 공원 면적과 건물 밀도를 고려하여 수목 피복률에 따른 냉각 효과를 추정했다.",
    abstract_eng:
      "We compared summer land surface temperatures in urban parks and nearby residential areas using satellite thermal imagery and tree canopy maps. We estimated the cooling effect of canopy cover while accounting for park size and building density.",
  },
  {
    topic: "청소년 수면과 학습",
    title: "중학생의 수면 규칙성과 수업 집중도의 관계",
    title_eng: "Sleep Regularity and Classroom Attention in Middle School Students",
    abstract:
      "중학생의 2주간 수면 일지와 교사의 수업 관찰 기록을 분석했다. 총 수면 시간과 학년을 통제한 뒤 취침 시각의 변동과 수업 집중도 사이의 연관성을 추정했다.",
    abstract_eng:
      "We analyzed two weeks of sleep diaries and teacher observations from middle school students. We estimated the association between bedtime variability and classroom attention after adjusting for total sleep time and grade level.",
  },
];
const fieldKeys = Object.keys(fields);
examples.forEach((item, i) => $("topic").add(new Option(item.topic, i)));
for (let n = 0; n <= 3; n++) {
  const group = document.createElement("optgroup");
  group.label = n === 0 ? "전체 입력" : n + "개 누락";
  for (let mask = 0; mask < 15; mask++) {
    const missing = fieldKeys.filter((_, i) => mask & (1 << i));
    if (missing.length !== n) continue;
    const name =
      n === 0
        ? "네 항목 모두 입력"
        : n === 3
          ? fields[fieldKeys.find((k) => !missing.includes(k))] + "만 입력"
          : missing.map((k) => fields[k]).join(" + ") + " 제외";
    group.append(new Option(name, mask));
  }
  $("pattern").append(group);
}
let draft = null;
function sampleStatus() {
  const n = fieldKeys.filter(
    (k) => $(k).value.trim() && !/^(nan|none|null|<na>)$/i.test($(k).value.trim()),
  ).length;
  $("sampleInfo").textContent = n + "개 입력 · " + (4 - n) + "개 누락";
}
function fillSample() {
  const example = examples[$("topic").selectedIndex];
  const mask = Number($("pattern").value);
  fieldKeys.forEach((key, i) => {
    $(key).value = mask & (1 << i) ? "" : example[key];
  });
  sampleStatus();
  clearResult();
}
function showExamples(open) {
  $("examples").hidden = !open;
  $("sample").setAttribute("aria-expanded", String(open));
  $("sample").textContent = open ? "예시 닫기" : "예시 불러오기";
}
$("sample").onclick = () => {
  if ($("examples").hidden) {
    draft = fieldKeys.map((k) => $(k).value);
    showExamples(true);
    fillSample();
  } else {
    fieldKeys.forEach((key, i) => ($(key).value = draft[i]));
    draft = null;
    showExamples(false);
    clearResult();
  }
};
$("topic").onchange = $("pattern").onchange = fillSample;
$("nextPattern").onclick = () => {
  const select = $("pattern");
  select.selectedIndex = (select.selectedIndex + 1) % select.options.length;
  fillSample();
};
$("form").oninput = (e) => {
  if (!fieldKeys.includes(e.target.id)) return;
  if (!$("examples").hidden) {
    $("sampleInfo").textContent = "직접 수정 중";
  }
  clearResult();
};
$("form").onreset = () => {
  draft = null;
  showExamples(false);
  queueMicrotask(clearResult);
};
function add(parent, tag, text = "", cls = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = cls;
  parent.append(el);
  return el;
}
function display(data) {
  const box = $("results");
  copyText = "";
  data.levels.forEach((items, i) => {
    const details = add(box, "details");
    const summary = add(details, "summary");
    add(summary, "small", levels[i]);
    items.forEach(({ label, score }, j) => {
      const row = add(j ? details : summary, "div", "", "row");
      add(row, "span", label);
      const percent = (score * 100).toFixed(1) + "%";
      add(row, "span", percent);
      if (!j) copyText += levels[i] + "  " + label + " (" + percent + ")\n";
    });
  });
  if (data.fields)
    add(box, "p", "분석 항목  ·  " + data.fields.map((k) => fields[k]).join(", "), "used");
  if (data.truncated)
    add(box, "p", "512토큰을 넘어 제목을 우선하고 나머지 입력을 줄였습니다.", "warn");
  add(
    box,
    "p",
    "각 단계를 펼치면 상위 3개 후보를 볼 수 있습니다. 점수는 단계별 모델 예측값으로, 분류 경로가 서로 맞지 않을 수 있습니다.",
  );
  $("empty").hidden = true;
  box.hidden = $("copy").hidden = false;
}
$("form").onsubmit = async (event) => {
  event.preventDefault();
  clearResult();
  const payload = Object.fromEntries(
    Object.keys(fields)
      .map((k) => [k, $(k).value.trim()])
      .filter(([, v]) => v && !/^(nan|none|null|<na>)$/i.test(v)),
  );
  if (!Object.keys(payload).length) {
    $("error").textContent = "제목이나 초록을 하나 이상 입력해 주세요.";
    return;
  }
  controller = new AbortController();
  const { signal } = controller;
  $("submit").disabled = true;
  $("empty").textContent = "연구 분야를 분석하고 있습니다…";
  try {
    const response = await fetch("api/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    if (signal.aborted) return;
    display(data);
    $("panel").focus({ preventScroll: true });
    if (matchMedia("(max-width:850px)").matches) $("panel").scrollIntoView({ behavior: "smooth" });
  } catch (e) {
    if (signal.aborted) return;
    $("empty").innerHTML = initial;
    $("error").textContent = "분류에 실패했습니다. 서버 연결과 입력 내용을 확인해 주세요.";
  } finally {
    if (!signal.aborted) {
      $("submit").disabled = false;
      statusCheck();
    }
  }
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(copyText);
    $("copy").textContent = "복사 완료";
  } catch {
    window.prompt("아래 결과를 복사하세요.", copyText);
  }
};
