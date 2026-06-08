const form = document.querySelector("#translatorForm");
const intensity = document.querySelector("#intensity");
const intensityValue = document.querySelector("#intensityValue");

const outputs = {
  sentence: document.querySelector("#humanSentence"),
  emotion: document.querySelector("#emotion"),
  need: document.querySelector("#need"),
  action: document.querySelector("#action"),
  notes: document.querySelector("#notes"),
  confidenceText: document.querySelector("#confidenceText"),
  confidenceFill: document.querySelector("#confidenceBar span"),
};

const profiles = {
  play: {
    sentence: "Je suis partant, joue avec moi.",
    emotion: "Joie ouverte",
    need: "Jeu cadré",
    action: "Propose un jouet et une règle simple.",
    notes: "Le corps souple et l'avant abaissé signalent souvent une invitation au jeu.",
  },
  alert: {
    sentence: "Quelque chose se passe, vérifie avec moi.",
    emotion: "Vigilance",
    need: "Réassurance",
    action: "Regarde la source, puis nomme calmement la situation.",
    notes: "Une queue haute et rapide peut indiquer excitation, alerte ou frustration selon le reste du corps.",
  },
  fear: {
    sentence: "Je ne suis pas à l'aise, laisse-moi de l'espace.",
    emotion: "Inquiétude",
    need: "Distance",
    action: "Éloigne le déclencheur et baisse la pression sociale.",
    notes: "Queue rentrée, oreilles plaquées et évitement du regard indiquent souvent un besoin de sécurité.",
  },
  frustration: {
    sentence: "Je veux y accéder, mais je n'y arrive pas.",
    emotion: "Frustration",
    need: "Guidage",
    action: "Récompense un comportement calme avant d'avancer.",
    notes: "Les aboiements répétés avec tension corporelle montent vite si l'objectif reste visible.",
  },
  discomfort: {
    sentence: "Quelque chose me gêne, fais attention.",
    emotion: "Inconfort",
    need: "Observation",
    action: "Réduis l'activité et surveille douleur, boiterie ou changement soudain.",
    notes: "Un changement brutal de comportement mérite une attention vétérinaire, surtout avec douleur possible.",
  },
  attention: {
    sentence: "J'ai besoin de toi maintenant.",
    emotion: "Demande sociale",
    need: "Contact",
    action: "Réponds brièvement, puis propose une consigne ou une routine.",
    notes: "Les gémissements peuvent demander aide, attention, sortie ou réconfort selon le contexte.",
  },
  calm: {
    sentence: "Je suis disponible, mais je reste tranquille.",
    emotion: "Calme",
    need: "Stabilité",
    action: "Garde l'ambiance prévisible et récompense le calme.",
    notes: "Un chien silencieux et détendu communique aussi : le relâchement est une information.",
  },
};

function readState() {
  const data = new FormData(form);
  return {
    sound: data.get("sound"),
    tail: data.get("tail"),
    ears: data.get("ears"),
    body: data.get("body"),
    context: data.get("context"),
    intensity: Number(data.get("intensity")),
    flags: data.getAll("flag"),
  };
}

function scoreState(state) {
  const scores = {
    play: 0,
    alert: 0,
    fear: 0,
    frustration: 0,
    discomfort: 0,
    attention: 0,
    calm: 0,
  };

  add(scores, {
    [`sound:${state.sound}`]: true,
    [`tail:${state.tail}`]: true,
    [`ears:${state.ears}`]: true,
    [`body:${state.body}`]: true,
    [`context:${state.context}`]: true,
  });

  if (state.intensity >= 4) {
    scores.alert += 1;
    scores.frustration += 1;
    scores.fear += state.tail === "tucked" || state.ears === "flat" ? 2 : 0;
  }

  if (state.intensity <= 2) {
    scores.calm += 2;
    scores.play += state.body === "play-bow" ? 1 : 0;
  }

  for (const flag of state.flags) {
    if (flag === "lip-licking" || flag === "yawning" || flag === "avoids-eye") scores.fear += 2;
    if (flag === "jumping") scores.attention += 2;
    if (flag === "freezing") {
      scores.fear += 3;
      scores.discomfort += 2;
    }
  }

  if (state.sound === "growl" && state.body === "tense") scores.fear += 2;
  if (state.sound === "bark" && state.context === "arrival") scores.alert += 3;
  if (state.context === "pain") scores.discomfort += 5;

  return scores;
}

function add(scores, facts) {
  const rules = {
    "sound:bark": { alert: 3, frustration: 1, attention: 1 },
    "sound:whine": { attention: 3, fear: 1, discomfort: 1 },
    "sound:growl": { fear: 3, frustration: 1 },
    "sound:howl": { attention: 2, fear: 1 },
    "sound:pant": { play: 1, discomfort: 2, calm: 1 },
    "sound:quiet": { calm: 2, discomfort: 1 },
    "tail:loose": { play: 3, calm: 2 },
    "tail:high-fast": { alert: 2, play: 1, frustration: 1 },
    "tail:low": { fear: 2, calm: 1 },
    "tail:tucked": { fear: 4, discomfort: 1 },
    "tail:stiff": { alert: 2, fear: 2, frustration: 2 },
    "ears:forward": { alert: 2, play: 1 },
    "ears:relaxed": { calm: 3, play: 1 },
    "ears:back": { fear: 2, attention: 1 },
    "ears:flat": { fear: 4 },
    "body:play-bow": { play: 5 },
    "body:relaxed": { calm: 4, play: 1 },
    "body:tense": { alert: 2, fear: 2, frustration: 2 },
    "body:crouched": { fear: 3, discomfort: 1 },
    "body:leaning": { alert: 2, frustration: 2 },
    "body:pacing": { attention: 2, frustration: 2, discomfort: 1 },
    "context:arrival": { alert: 3, play: 1 },
    "context:alone": { attention: 2, fear: 2 },
    "context:play": { play: 4 },
    "context:food": { frustration: 2, attention: 2 },
    "context:walk": { attention: 2, play: 2 },
    "context:stranger": { fear: 2, alert: 2 },
    "context:pain": { discomfort: 5 },
    "context:unknown": { calm: 1 },
  };

  Object.keys(facts).forEach((fact) => {
    const weights = rules[fact];
    if (!weights) return;
    Object.entries(weights).forEach(([key, value]) => {
      scores[key] += value;
    });
  });
}

function interpret() {
  const state = readState();
  intensityValue.value = state.intensity;
  intensityValue.textContent = state.intensity;

  const scores = scoreState(state);
  const ranked = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  const [winner, topScore] = ranked[0];
  const runnerUpScore = ranked[1][1];
  const confidence = Math.max(56, Math.min(94, 58 + topScore * 3 + (topScore - runnerUpScore) * 4));
  const profile = profiles[winner];

  outputs.sentence.textContent = `“${profile.sentence}”`;
  outputs.emotion.textContent = profile.emotion;
  outputs.need.textContent = profile.need;
  outputs.action.textContent = profile.action;
  outputs.notes.textContent = profile.notes;
  outputs.confidenceText.textContent = `Confiance ${confidence}%`;
  outputs.confidenceFill.style.width = `${confidence}%`;
}

form.addEventListener("input", interpret);
form.addEventListener("change", interpret);
interpret();
