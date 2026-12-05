import {
  FilesetResolver,
  HandLandmarker,
} from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';
import { DEFAULT_GESTURES, classifyHands, GestureSmoother } from './gestures.js';

const STORAGE_KEYS = {
  phrases: 'gesturevoice_phrases_v1',
  settings: 'gesturevoice_settings_v1',
};

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const FINGERTIPS = new Set([4, 8, 12, 16, 20]);
const RING_CIRCUMFERENCE = 169.65;

// DOM Elements
const video = document.getElementById('webcam');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const cameraStage = document.querySelector('.camera-stage');
const cameraPlaceholder = document.getElementById('cameraPlaceholder');
const startCameraBtn = document.getElementById('startCameraBtn');
const toggleCameraBtn = document.getElementById('toggleCameraBtn');
const mirrorBtn = document.getElementById('mirrorBtn');
const modelStatus = document.getElementById('modelStatus');
const themeToggle = document.getElementById('themeToggle');
const sosButton = document.getElementById('sosButton');

const dwellProgressCircle = document.getElementById('dwellProgressCircle');
const hudEmoji = document.getElementById('hudEmoji');
const hudGestureName = document.getElementById('hudGestureName');
const hudPhrase = document.getElementById('hudPhrase');

const fingerChips = {
  thumb: document.getElementById('f-thumb'),
  index: document.getElementById('f-index'),
  middle: document.getElementById('f-middle'),
  ring: document.getElementById('f-ring'),
  pinky: document.getElementById('f-pinky'),
};

const modeInstantBtn = document.getElementById('modeInstantBtn');
const modeSentenceBtn = document.getElementById('modeSentenceBtn');
const instantOutput = document.getElementById('instantOutput');
const sentenceBuilder = document.getElementById('sentenceBuilder');
const lastSpokenText = document.getElementById('lastSpokenText');
const repeatLastBtn = document.getElementById('repeatLastBtn');
const sentenceTokensEl = document.getElementById('sentenceTokens');
const speakSentenceBtn = document.getElementById('speakSentenceBtn');
const undoTokenBtn = document.getElementById('undoTokenBtn');
const clearSentenceBtn = document.getElementById('clearSentenceBtn');

const voiceSelect = document.getElementById('voiceSelect');
const dwellSlider = document.getElementById('dwellSlider');
const dwellValueLabel = document.getElementById('dwellValueLabel');
const rateSlider = document.getElementById('rateSlider');
const rateValueLabel = document.getElementById('rateValueLabel');
const chimeToggle = document.getElementById('chimeToggle');

const gestureGrid = document.getElementById('gestureGrid');
const resetPhrasesBtn = document.getElementById('resetPhrasesBtn');
const historyList = document.getElementById('historyList');
const clearHistoryBtn = document.getElementById('clearHistoryBtn');

const editDialog = document.getElementById('editDialog');
const editForm = document.getElementById('editForm');
const editGestureTitle = document.getElementById('editGestureTitle');
const editPhraseInput = document.getElementById('editPhraseInput');
const cancelEditBtn = document.getElementById('cancelEditBtn');

// App State
let handLandmarker = null;
let stream = null;
let isRunning = false;
let isMirrored = true;
let lastVideoTime = -1;
let speechMode = 'instant'; // 'instant' | 'sentence'
let sentenceTokens = [];
let lastSpoken = '';
let editingGestureId = null;

const smoother = new GestureSmoother(6, 4);
let currentCandidateId = null;
let dwellStartMs = 0;
let triggeredForCurrentHold = false;
let cooldownUntilMs = 0;

let gestures = loadGestures();
let settings = loadSettings();

// ---------- Persistence ----------
function loadGestures() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEYS.phrases) || '{}');
    return DEFAULT_GESTURES.map((g) => ({
      ...g,
      phrase: typeof saved[g.id] === 'string' && saved[g.id].trim() ? saved[g.id] : g.phrase,
    }));
  } catch {
    return DEFAULT_GESTURES.map((g) => ({ ...g }));
  }
}

function saveGestures() {
  const map = {};
  for (const g of gestures) {
    map[g.id] = g.phrase;
  }
  localStorage.setItem(STORAGE_KEYS.phrases, JSON.stringify(map));
}

function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEYS.settings) || '{}');
    return {
      dwellMs: Number(saved.dwellMs) || 800,
      rate: Number(saved.rate) || 1.0,
      chime: saved.chime !== undefined ? Boolean(saved.chime) : true,
      lightTheme: Boolean(saved.lightTheme),
      voiceURI: saved.voiceURI || '',
    };
  } catch {
    return { dwellMs: 800, rate: 1.0, chime: true, lightTheme: false, voiceURI: '' };
  }
}

function saveSettings() {
  localStorage.setItem(STORAGE_KEYS.settings, JSON.stringify(settings));
}

// ---------- Initialization ----------
function applySettingsToUI() {
  dwellSlider.value = String(settings.dwellMs);
  dwellValueLabel.textContent = `${(settings.dwellMs / 1000).toFixed(1)}s`;
  rateSlider.value = String(settings.rate);
  rateValueLabel.textContent = `${settings.rate.toFixed(1)}x`;
  chimeToggle.checked = settings.chime;

  if (settings.lightTheme) {
    document.body.classList.add('light-theme');
    themeToggle.textContent = '🌙 Dark Mode';
  } else {
    document.body.classList.remove('light-theme');
    themeToggle.textContent = '☀️ Light Mode';
  }

  cameraStage.classList.toggle('mirrored', isMirrored);
}

function setStatus(state, text) {
  modelStatus.classList.remove('ready', 'error');
  if (state) modelStatus.classList.add(state);
  modelStatus.querySelector('.status-text').textContent = text;
}

async function initHandLandmarker() {
  try {
    setStatus('', 'Loading hand tracking AI...');
    const vision = await FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
    );
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
        delegate: 'GPU',
      },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.55,
    });
    setStatus('ready', 'AI Ready');
  } catch (err) {
    console.error('MediaPipe init error:', err);
    setStatus('error', 'AI Load Failed (Check Internet)');
  }
}

// ---------- Audio & Text-to-Speech ----------
let audioCtx = null;
function playChime() {
  if (!settings.chime) return;
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(660, audioCtx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(880, audioCtx.currentTime + 0.09);
    gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.16);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + 0.17);
  } catch {
    // Ignore audio context restrictions
  }
}

function populateVoices() {
  if (!('speechSynthesis' in window)) return;
  const voices = window.speechSynthesis.getVoices();
  voiceSelect.innerHTML = '';

  if (voices.length === 0) {
    const opt = document.createElement('option');
    opt.textContent = 'Default System Voice';
    opt.value = '';
    voiceSelect.appendChild(opt);
    return;
  }

  voices.forEach((v) => {
    const opt = document.createElement('option');
    opt.value = v.voiceURI;
    opt.textContent = `${v.name} (${v.lang})`;
    if (settings.voiceURI && v.voiceURI === settings.voiceURI) {
      opt.selected = true;
    } else if (!settings.voiceURI && v.default) {
      opt.selected = true;
    }
    voiceSelect.appendChild(opt);
  });
}

function speakText(text, { urgent = false } = {}) {
  const clean = (text || '').trim();
  if (!clean) return;

  lastSpoken = clean;
  lastSpokenText.textContent = clean;
  addHistoryItem(clean);
  playChime();

  if (!('speechSynthesis' in window)) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(clean);
  utterance.rate = urgent ? Math.min(1.15, settings.rate + 0.1) : settings.rate;
  utterance.pitch = urgent ? 1.15 : 1.0;

  const voices = window.speechSynthesis.getVoices();
  const chosen = voices.find((v) => v.voiceURI === settings.voiceURI);
  if (chosen) utterance.voice = chosen;

  window.speechSynthesis.speak(utterance);
}

// ---------- UI Rendering ----------
function renderGestureGrid() {
  gestureGrid.innerHTML = '';
  for (const g of gestures) {
    const card = document.createElement('div');
    card.className = `gesture-card${g.category === 'urgent' ? ' urgent' : ''}`;
    card.dataset.id = g.id;
    card.setAttribute('role', 'button');
    card.setAttribute('tabindex', '0');
    card.setAttribute('aria-label', `${g.name}: ${g.phrase}`);

    card.innerHTML = `
      <div class="gesture-card-top">
        <span class="gesture-emoji">${g.emoji}</span>
        <button class="edit-phrase-btn" type="button" title="Customize phrase">✏️</button>
      </div>
      <div class="gesture-name">${g.name}</div>
      <div class="gesture-pattern">${g.pattern}</div>
      <div class="gesture-phrase">“${g.phrase}”</div>
    `;

    card.addEventListener('click', (e) => {
      if (e.target.closest('.edit-phrase-btn')) {
        openEditModal(g);
        return;
      }
      handleGestureActivation(g);
    });

    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        handleGestureActivation(g);
      }
    });

    gestureGrid.appendChild(card);
  }
}

function highlightGestureCard(gestureId, stateClass = 'detected') {
  const cards = gestureGrid.querySelectorAll('.gesture-card');
  cards.forEach((c) => {
    c.classList.remove('detected', 'triggered');
    if (gestureId && c.dataset.id === gestureId) {
      c.classList.add(stateClass);
    }
  });
}

function addHistoryItem(text) {
  const empty = historyList.querySelector('.history-empty');
  if (empty) empty.remove();

  const li = document.createElement('li');
  li.className = 'history-item';
  const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

  const span = document.createElement('span');
  span.innerHTML = `<span class="history-time">${time}</span>${escapeHtml(text)}`;

  const btn = document.createElement('button');
  btn.className = 'btn btn-sm btn-secondary';
  btn.textContent = '🔊';
  btn.title = 'Speak again';
  btn.addEventListener('click', () => speakText(text));

  li.append(span, btn);
  historyList.prepend(li);

  while (historyList.children.length > 20) {
    historyList.lastElementChild.remove();
  }
}

function escapeHtml(str) {
  return str.replace(/[&<>"']/g, (m) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[m]));
}

function renderSentenceTokens() {
  sentenceTokensEl.innerHTML = '';
  if (sentenceTokens.length === 0) {
    sentenceTokensEl.innerHTML =
      '<span class="sentence-placeholder">Hold gestures to add words to your sentence...</span>';
    return;
  }
  for (const token of sentenceTokens) {
    const chip = document.createElement('span');
    chip.className = 'token-chip';
    chip.textContent = token;
    sentenceTokensEl.appendChild(chip);
  }
}

function handleGestureActivation(gesture) {
  if (!gesture) return;
  highlightGestureCard(gesture.id, 'triggered');

  if (gesture.id === 'emergency_sos') {
    speakText(gesture.phrase, { urgent: true });
    return;
  }

  if (speechMode === 'instant') {
    speakText(gesture.phrase);
  } else {
    sentenceTokens.push(gesture.phrase);
    renderSentenceTokens();
    playChime();
  }
}

// ---------- Edit Modal ----------
function openEditModal(gesture) {
  editingGestureId = gesture.id;
  editGestureTitle.textContent = `${gesture.emoji} ${gesture.name} (${gesture.pattern})`;
  editPhraseInput.value = gesture.phrase;
  editDialog.showModal();
}

editForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const nextPhrase = editPhraseInput.value.trim();
  if (!nextPhrase || !editingGestureId) return;
  const target = gestures.find((g) => g.id === editingGestureId);
  if (target) {
    target.phrase = nextPhrase;
    saveGestures();
    renderGestureGrid();
  }
  editDialog.close();
});

cancelEditBtn.addEventListener('click', () => editDialog.close());

// ---------- Camera & Detection Loop ----------
async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    cameraPlaceholder.classList.add('hidden');
    toggleCameraBtn.disabled = false;
    toggleCameraBtn.textContent = 'Pause Camera';
    isRunning = true;
    requestAnimationFrame(detectionLoop);
  } catch (err) {
    console.error('Camera error:', err);
    setStatus('error', 'Camera Permission Denied');
    alert('Could not access camera. Please allow webcam permissions and reload.');
  }
}

function toggleCamera() {
  if (!stream) return;
  isRunning = !isRunning;
  if (isRunning) {
    video.play();
    toggleCameraBtn.textContent = 'Pause Camera';
    requestAnimationFrame(detectionLoop);
  } else {
    video.pause();
    toggleCameraBtn.textContent = 'Resume Camera';
    resetDwell();
  }
}

function updateFingerChips(states) {
  for (const key of Object.keys(fingerChips)) {
    fingerChips[key].classList.toggle('active', Boolean(states && states[key]));
  }
}

function setDwellProgress(fraction) {
  const clamped = Math.max(0, Math.min(1, fraction));
  dwellProgressCircle.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - clamped));
}

function resetDwell() {
  currentCandidateId = null;
  dwellStartMs = 0;
  triggeredForCurrentHold = false;
  setDwellProgress(0);
  highlightGestureCard(null);
}

function drawHands(allLandmarks) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!allLandmarks || allLandmarks.length === 0) return;

  for (const landmarks of allLandmarks) {
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 3;
    for (const [start, end] of HAND_CONNECTIONS) {
      const a = landmarks[start];
      const b = landmarks[end];
      ctx.beginPath();
      ctx.moveTo(a.x * canvas.width, a.y * canvas.height);
      ctx.lineTo(b.x * canvas.width, b.y * canvas.height);
      ctx.stroke();
    }

    for (let i = 0; i < landmarks.length; i++) {
      const pt = landmarks[i];
      const isTip = FINGERTIPS.has(i);
      ctx.fillStyle = isTip ? '#22c55e' : '#f8fafc';
      ctx.beginPath();
      ctx.arc(pt.x * canvas.width, pt.y * canvas.height, isTip ? 6 : 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function detectionLoop() {
  if (!isRunning) return;

  if (video.readyState >= 2) {
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    if (handLandmarker && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      const nowMs = performance.now();
      const result = handLandmarker.detectForVideo(video, nowMs);
      const allLandmarks = result?.landmarks || [];

      drawHands(allLandmarks);
      const raw = classifyHands(allLandmarks);
      updateFingerChips(raw.states);

      const smoothedId = smoother.push(raw.id);

      if (!smoothedId) {
        resetDwell();
        hudEmoji.textContent = allLandmarks.length > 0 ? '🤚' : '✋';
        hudGestureName.textContent =
          allLandmarks.length > 0 ? 'Adjusting fingers...' : 'Show a hand gesture';
        hudPhrase.textContent = 'Hold steady to speak';
      } else {
        const gesture = gestures.find((g) => g.id === smoothedId);
        if (gesture) {
          hudEmoji.textContent = gesture.emoji;
          hudGestureName.textContent = gesture.name;
          hudPhrase.textContent = `“${gesture.phrase}”`;

          if (smoothedId !== currentCandidateId) {
            currentCandidateId = smoothedId;
            dwellStartMs = nowMs;
            triggeredForCurrentHold = false;
            highlightGestureCard(smoothedId, 'detected');
          }

          if (!triggeredForCurrentHold && nowMs >= cooldownUntilMs) {
            const elapsed = nowMs - dwellStartMs;
            const progress = elapsed / settings.dwellMs;
            setDwellProgress(progress);

            if (progress >= 1) {
              triggeredForCurrentHold = true;
              cooldownUntilMs = nowMs + 1100;
              setDwellProgress(1);
              handleGestureActivation(gesture);
            }
          }
        }
      }
    }
  }

  requestAnimationFrame(detectionLoop);
}

// ---------- Event Listeners ----------
startCameraBtn.addEventListener('click', startCamera);
toggleCameraBtn.addEventListener('click', toggleCamera);

mirrorBtn.addEventListener('click', () => {
  isMirrored = !isMirrored;
  cameraStage.classList.toggle('mirrored', isMirrored);
  mirrorBtn.textContent = `Mirror: ${isMirrored ? 'On' : 'Off'}`;
});

themeToggle.addEventListener('click', () => {
  settings.lightTheme = !settings.lightTheme;
  saveSettings();
  applySettingsToUI();
});

sosButton.addEventListener('click', () => {
  const sos = gestures.find((g) => g.id === 'emergency_sos');
  speakText(sos ? sos.phrase : 'Emergency! Please help me immediately!', { urgent: true });
});

modeInstantBtn.addEventListener('click', () => {
  speechMode = 'instant';
  modeInstantBtn.classList.add('active');
  modeSentenceBtn.classList.remove('active');
  instantOutput.classList.remove('hidden');
  sentenceBuilder.classList.add('hidden');
});

modeSentenceBtn.addEventListener('click', () => {
  speechMode = 'sentence';
  modeSentenceBtn.classList.add('active');
  modeInstantBtn.classList.remove('active');
  sentenceBuilder.classList.remove('hidden');
  instantOutput.classList.add('hidden');
});

repeatLastBtn.addEventListener('click', () => {
  if (lastSpoken) speakText(lastSpoken);
});

speakSentenceBtn.addEventListener('click', () => {
  if (sentenceTokens.length === 0) return;
  speakText(sentenceTokens.join('. '));
});

undoTokenBtn.addEventListener('click', () => {
  sentenceTokens.pop();
  renderSentenceTokens();
});

clearSentenceBtn.addEventListener('click', () => {
  sentenceTokens = [];
  renderSentenceTokens();
});

dwellSlider.addEventListener('input', () => {
  settings.dwellMs = Number(dwellSlider.value);
  dwellValueLabel.textContent = `${(settings.dwellMs / 1000).toFixed(1)}s`;
  saveSettings();
});

rateSlider.addEventListener('input', () => {
  settings.rate = Number(rateSlider.value);
  rateValueLabel.textContent = `${settings.rate.toFixed(1)}x`;
  saveSettings();
});

chimeToggle.addEventListener('change', () => {
  settings.chime = chimeToggle.checked;
  saveSettings();
});

voiceSelect.addEventListener('change', () => {
  settings.voiceURI = voiceSelect.value;
  saveSettings();
});

resetPhrasesBtn.addEventListener('click', () => {
  localStorage.removeItem(STORAGE_KEYS.phrases);
  gestures = loadGestures();
  renderGestureGrid();
});

clearHistoryBtn.addEventListener('click', () => {
  historyList.innerHTML = '<li class="history-empty">Spoken phrases will appear here.</li>';
});

// Boot
applySettingsToUI();
renderGestureGrid();
populateVoices();
if ('speechSynthesis' in window) {
  window.speechSynthesis.onvoiceschanged = populateVoices;
}
initHandLandmarker();
