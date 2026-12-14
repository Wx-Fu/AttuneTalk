const $ = id => document.getElementById(id);
const state = { data: null, index: 0, mode: 'pair', videos: [], playing: false, duration: 0, sound: true, speed: 1, frame: null, generation: 0, internalSeeks: new WeakSet() };
const formatTime = seconds => `${Math.floor(Math.max(0, seconds) / 60)}:${String(Math.floor(Math.max(0, seconds) % 60)).padStart(2, '0')}`;
const gt = { id: 'gt', name: 'Ground-truth reference', category: 'Reference', note: 'Source video · audio reference' };
const methods = () => new Map(state.data.methods.map(method => [method.id, method]));

function showError(message = '') {
  $('errorMessage').textContent = message;
  $('errorMessage').hidden = !message;
}
function updateTransport() {
  $('playButton').querySelector('span').textContent = state.playing ? 'Pause comparison' : 'Play comparison';
  $('playButton').querySelector('path').setAttribute('d', state.playing ? 'M7 5h4v14H7Zm6 0h4v14h-4Z' : 'm8 5 11 7-11 7Z');
  $('playbackStatus').textContent = state.playing ? 'Playing' : 'Paused';
}
function pauseGroup() {
  state.playing = false;
  cancelAnimationFrame(state.frame);
  for (const video of state.videos) video.pause();
  updateTransport();
}
function setTime(video, time) {
  if (Math.abs(video.currentTime - time) < .035 || video.readyState < 1) return;
  state.internalSeeks.add(video);
  video.addEventListener('seeked', () => state.internalSeeks.delete(video), { once: true });
  video.currentTime = time;
}
function seekGroup(time) {
  const target = Math.min(Math.max(0, time), state.duration);
  for (const video of state.videos) setTime(video, target);
  $('seek').value = String(target);
  $('currentTime').textContent = formatTime(target);
}
function tick() {
  if (!state.playing) return;
  const reference = state.videos[0];
  const time = reference.currentTime;
  if (time >= state.duration - .045) {
    pauseGroup();
    seekGroup(state.duration);
    return;
  }
  for (const video of state.videos.slice(1)) {
    if (!video.seeking && Math.abs(video.currentTime - time) > .14) setTime(video, time);
  }
  $('seek').value = String(time);
  $('currentTime').textContent = formatTime(time);
  state.frame = requestAnimationFrame(tick);
}
async function playGroup() {
  if (state.playing || $('playButton').disabled) return;
  if (state.videos[0].currentTime >= state.duration - .08) seekGroup(0);
  state.playing = true;
  updateTransport();
  const generation = state.generation;
  const results = await Promise.allSettled(state.videos.map(video => video.play()));
  if (generation !== state.generation) return;
  if (results.some(result => result.status === 'rejected')) {
    pauseGroup();
    showError('Playback could not start. Use the controls on a video or try again.');
    return;
  }
  showError();
  tick();
}
function updateReady(generation) {
  if (generation !== state.generation) return;
  const ready = state.videos.length && state.videos.every(video => video.readyState >= 1 && Number.isFinite(video.duration) && video.duration > 0 && !video.error);
  $('playButton').disabled = !ready;
  $('seek').disabled = !ready;
  if (!ready) return;
  state.duration = Math.min(...state.videos.map(video => video.duration));
  $('seek').max = String(state.duration);
  $('totalTime').textContent = formatTime(state.duration);
  $('playbackStatus').textContent = 'Ready';
}
function makeCard(method, sample, generation) {
  const card = document.createElement('article');
  card.className = `video-card${method.ours ? ' ours' : ''}`;
  const heading = document.createElement('div');
  heading.className = 'card-heading';
  const titleGroup = document.createElement('div');
  const category = document.createElement('span');
  category.className = 'category';
  category.textContent = method.category || (method.ours ? 'AttuneTalk' : 'Baseline');
  const name = document.createElement('h3');
  name.textContent = method.name;
  titleGroup.append(category, name);
  heading.append(titleGroup);
  if (method.ours) {
    const tag = document.createElement('span');
    tag.className = 'method-label';
    tag.textContent = 'Ours';
    heading.append(tag);
  }
  const wrap = document.createElement('div');
  wrap.className = 'video-wrap';
  const video = document.createElement('video');
  video.src = sample.videos[method.id];
  video.poster = sample.poster;
  video.preload = 'metadata';
  video.playsInline = true;
  video.controls = true;
  video.muted = method.id !== 'gt' || !state.sound;
  video.playbackRate = state.speed;
  video.setAttribute('aria-label', `${sample.label}: ${method.name}`);
  wrap.append(video);
  const caption = document.createElement('div');
  caption.className = 'card-caption';
  const note = document.createElement('span');
  note.textContent = method.note || (method.ours ? 'Binding-aware trajectory optimization' : 'Generated result');
  const full = document.createElement('button');
  full.className = 'fullscreen';
  full.setAttribute('aria-label', `View ${method.name} fullscreen`);
  full.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/></svg>';
  full.addEventListener('click', () => {
    if (wrap.requestFullscreen) wrap.requestFullscreen().catch(() => {});
    else if (video.webkitEnterFullscreen) video.webkitEnterFullscreen();
  });
  caption.append(note, full);
  card.append(heading, wrap, caption);
  const current = () => generation === state.generation;
  video.addEventListener('loadedmetadata', () => updateReady(generation));
  video.addEventListener('play', () => { if (current() && !state.playing) playGroup(); });
  video.addEventListener('pause', () => { if (current() && state.playing && !video.ended) pauseGroup(); });
  video.addEventListener('ended', () => { if (current()) pauseGroup(); });
  video.addEventListener('seeking', () => {
    if (!current() || state.internalSeeks.has(video)) return;
    seekGroup(video.currentTime);
  });
  video.addEventListener('ratechange', () => {
    if (!current() || video.playbackRate === state.speed) return;
    state.speed = video.playbackRate;
    for (const other of state.videos) other.playbackRate = state.speed;
    if ([.5, 1, 1.5].includes(state.speed)) $('speedSelect').value = String(state.speed);
  });
  video.addEventListener('error', () => {
    if (!current()) return;
    pauseGroup();
    $('playButton').disabled = true;
    note.textContent = 'Video unavailable';
    showError(`${method.name} could not be loaded. Please reload this conversation.`);
  });
  state.videos.push(video);
  return card;
}
function renderVideos() {
  pauseGroup();
  state.generation += 1;
  const generation = state.generation;
  state.videos = [];
  state.duration = 0;
  showError();
  $('seek').value = '0';
  $('seek').disabled = true;
  $('currentTime').textContent = '0:00';
  $('totalTime').textContent = '0:00';
  $('playButton').disabled = true;
  $('playbackStatus').textContent = 'Loading…';
  const lookup = methods();
  const selected = state.mode === 'all'
    ? [gt, ...state.data.methods.filter(method => method.ours), ...state.data.methods.filter(method => !method.ours)]
    : [gt, lookup.get($('baselineSelect').value), lookup.get($('oursSelect').value)];
  const sample = state.data.samples[state.index];
  const grid = $('videoGrid');
  grid.classList.toggle('all-methods', state.mode === 'all');
  grid.replaceChildren(...selected.map(method => makeCard(method, sample, generation)));
  $('samplePosition').textContent = `${String(state.index + 1).padStart(2, '0')} / ${String(state.data.samples.length).padStart(2, '0')}`;
  [...$('sampleNav').children].forEach((button, index) => {
    button.classList.toggle('active', index === state.index);
    button.setAttribute('aria-pressed', String(index === state.index));
  });
  updateReady(generation);
}
function chooseSample(index) {
  state.index = (index + state.data.samples.length) % state.data.samples.length;
  renderVideos();
}
function chooseView(mode) {
  state.mode = mode;
  $('pairView').classList.toggle('active', mode === 'pair');
  $('pairView').setAttribute('aria-pressed', String(mode === 'pair'));
  $('allView').classList.toggle('active', mode === 'all');
  $('allView').setAttribute('aria-pressed', String(mode === 'all'));
  $('selectors').hidden = mode === 'all';
  renderVideos();
}
async function init() {
  const response = await fetch('data.json');
  if (!response.ok) throw new Error('The video gallery could not be loaded.');
  state.data = await response.json();
  if (!state.data.samples.length || state.data.methods.length !== 7) throw new Error('The video manifest is incomplete.');
  $('sampleCount').textContent = state.data.samples.length;
  for (const [index, sample] of state.data.samples.entries()) {
    const button = document.createElement('button');
    button.className = 'sample-tile';
    button.setAttribute('aria-label', `Open ${sample.label}`);
    const image = document.createElement('img');
    image.src = sample.poster;
    image.alt = '';
    const label = document.createElement('span');
    label.textContent = sample.label;
    button.append(image, label);
    button.addEventListener('click', () => chooseSample(index));
    $('sampleNav').append(button);
  }
  $('playButton').addEventListener('click', () => state.playing ? pauseGroup() : playGroup());
  $('restartButton').addEventListener('click', () => seekGroup(0));
  $('seek').addEventListener('input', event => seekGroup(Number(event.target.value)));
  $('soundButton').addEventListener('click', () => {
    state.sound = !state.sound;
    state.videos[0].muted = !state.sound;
    $('soundButton').textContent = state.sound ? 'Reference audio on' : 'Reference audio off';
    $('soundButton').setAttribute('aria-pressed', String(state.sound));
  });
  $('speedSelect').addEventListener('change', event => {
    state.speed = Number(event.target.value);
    for (const video of state.videos) video.playbackRate = state.speed;
  });
  $('baselineSelect').addEventListener('change', () => {
    if ($('baselineSelect').value === 'multitalk') $('oursSelect').value = 'attunetalk_multi';
    if ($('baselineSelect').value === 'hunyuanvideo') $('oursSelect').value = 'attunetalk_hunyuan';
    renderVideos();
  });
  $('oursSelect').addEventListener('change', renderVideos);
  $('pairView').addEventListener('click', () => chooseView('pair'));
  $('allView').addEventListener('click', () => chooseView('all'));
  $('previousSample').addEventListener('click', () => chooseSample(state.index - 1));
  $('nextSample').addEventListener('click', () => chooseSample(state.index + 1));
  document.addEventListener('visibilitychange', () => { if (document.hidden) pauseGroup(); });
  renderVideos();
}
init().catch(error => { showError(error.message); $('playbackStatus').textContent = 'Unavailable'; });
