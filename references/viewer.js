(function () {
  'use strict';

  var DEFAULT_FPS = 25;
  var CONTACT_WINDOW_SEC = 0.75;
  var LOOP_MODES = ['clip', 'window', 'off'];
  var LOOP_LABELS = {
    clip: 'Loop: Clip',
    window: 'Loop: Contact \u00B10.75s',
    off: 'Loop: Off'
  };

  var KIND_META = {
    overhead: { label: 'Overhead', short: 'OH', weight: 7 },
    drop: { label: 'Drop Shot', short: 'DROP', weight: 6 },
    lob: { label: 'Lob', short: 'LOB', weight: 5 },
    volley: { label: 'Volley', short: 'VOL', weight: 4 },
    slice: { label: 'Slice', short: 'SLC', weight: 3 },
    serve: { label: 'Serve', short: 'SRV', weight: 2 },
    ground: { label: 'Ground', short: 'GRD', weight: 1 },
    unknown: { label: 'Other', short: 'UNK', weight: 0 }
  };

  var CONFIDENCE_RANK = { high: 3, medium: 2, low: 1 };
  var CONFIDENCE_LABEL = { high: 'High Conf', medium: 'Med Conf', low: 'Low Conf' };

  function clamp(value, min, max) {
    if (value < min) return min;
    if (value > max) return max;
    return value;
  }

  function sanitizeHttpUrl(rawUrl) {
    if (typeof rawUrl !== 'string') return null;
    var trimmed = rawUrl.trim();
    if (!trimmed) return null;
    try {
      var parsed = new URL(trimmed);
      if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
        return parsed.href;
      }
    } catch (_err) {
      return null;
    }
    return null;
  }

  function normalizeEnum(value, allowed, fallback) {
    if (typeof value !== 'string') return fallback;
    var lower = value.trim().toLowerCase();
    return allowed.indexOf(lower) !== -1 ? lower : fallback;
  }

  function normalizeStroke(raw, index) {
    if (!raw || typeof raw !== 'object') return null;

    var id = raw.id !== undefined && raw.id !== null && String(raw.id).trim() !== ''
      ? String(raw.id).trim()
      : 'stroke-' + (index + 1);
    var source = typeof raw.source === 'string' && raw.source.trim() ? raw.source.trim() : 'unknown';
    var player = typeof raw.player === 'string' ? raw.player.trim() : '';
    var rawUrl = typeof raw.url === 'string' ? raw.url.trim() : '';
    var safeUrl = sanitizeHttpUrl(rawUrl);

    var numTime = Number(raw.time);
    var time = raw.time !== null && raw.time !== '' && Number.isFinite(numTime) ? numTime : null;

    var side = normalizeEnum(raw.side, ['near', 'far'], 'unknown');
    var hand = normalizeEnum(raw.hand, ['forehand', 'backhand'], 'unknown');
    var kind = normalizeEnum(
      raw.kind,
      ['ground', 'slice', 'lob', 'drop', 'volley', 'serve', 'overhead'],
      'unknown'
    );
    var confidence = normalizeEnum(raw.confidence, ['high', 'medium', 'low'], 'low');

    var clip = typeof raw.clip === 'string' ? raw.clip.trim() : '';
    var poster = typeof raw.poster === 'string' ? raw.poster.trim() : '';
    var notes = typeof raw.notes === 'string' ? raw.notes.trim() : '';

    var numContact = Number(raw.contact);
    var contactExplicit =
      raw.contact !== undefined &&
      raw.contact !== null &&
      raw.contact !== '' &&
      Number.isFinite(numContact) &&
      numContact >= 0
        ? numContact
        : null;

    var numFps = Number(raw.fps);
    var fpsExplicit =
      raw.fps !== undefined &&
      raw.fps !== null &&
      raw.fps !== '' &&
      Number.isFinite(numFps) &&
      numFps > 0;
    var fps = fpsExplicit ? numFps : DEFAULT_FPS;

    var twoHanded = typeof raw.twoHanded === 'boolean' ? raw.twoHanded : null;
    var gripLabel = twoHanded === true ? '2H' : twoHanded === false ? '1H' : '';

    var searchText = [
      id,
      player,
      source,
      rawUrl,
      side,
      hand,
      kind,
      (KIND_META[kind] && KIND_META[kind].label) || '',
      confidence,
      gripLabel,
      twoHanded === true ? 'two-handed' : twoHanded === false ? 'one-handed' : '',
      notes,
      time !== null ? time.toFixed(3) + 's' : ''
    ].join(' ').toLowerCase();

    return {
      index: index,
      id: id,
      player: player,
      source: source,
      rawUrl: rawUrl,
      safeUrl: safeUrl,
      time: time,
      side: side,
      hand: hand,
      kind: kind,
      confidence: confidence,
      clip: clip,
      poster: poster,
      notes: notes,
      contactExplicit: contactExplicit,
      fps: fps,
      fpsExplicit: fpsExplicit,
      twoHanded: twoHanded,
      kindCount: 0,
      rarityScore: 0,
      isRare: false,
      searchText: searchText
    };
  }

  function buildCatalog(rawInput) {
    var hasGlobal = Array.isArray(rawInput);
    var list = hasGlobal ? rawInput : [];
    var strokes = [];
    var kindCounts = {};
    var sourceCounts = {};
    var lowConfCount = 0;

    for (var i = 0; i < list.length; i += 1) {
      var normalized = normalizeStroke(list[i], i);
      if (!normalized) continue;
      strokes.push(normalized);
      kindCounts[normalized.kind] = (kindCounts[normalized.kind] || 0) + 1;
      sourceCounts[normalized.source] = (sourceCounts[normalized.source] || 0) + 1;
      if (normalized.confidence === 'low') lowConfCount += 1;
    }

    var total = strokes.length;
    var rareThreshold = Math.max(4, Math.ceil(total * 0.15));
    var rareCount = 0;

    for (var j = 0; j < strokes.length; j += 1) {
      var s = strokes[j];
      var count = kindCounts[s.kind] || 1;
      var meta = KIND_META[s.kind] || KIND_META.unknown;
      s.kindCount = count;
      // Inverse frequency dominates; domain weight breaks ties toward specialized shots.
      s.rarityScore = (1000 / count) + meta.weight * 12 + (CONFIDENCE_RANK[s.confidence] || 0);
      s.isRare = s.kind !== 'ground' && s.kind !== 'unknown' && (count <= rareThreshold || meta.weight >= 4);
      if (s.isRare) rareCount += 1;
    }

    var kindsPresent = Object.keys(kindCounts).sort(function (a, b) {
      var diff = kindCounts[a] - kindCounts[b];
      if (diff !== 0) return diff;
      return ((KIND_META[b] && KIND_META[b].weight) || 0) - ((KIND_META[a] && KIND_META[a].weight) || 0);
    });

    var sources = Object.keys(sourceCounts).sort(function (a, b) {
      return a.localeCompare(b);
    });

    return {
      hasGlobal: hasGlobal,
      strokes: strokes,
      byId: strokes.reduce(function (map, item) {
        map[item.id] = item;
        return map;
      }, Object.create(null)),
      kindCounts: kindCounts,
      kindsPresent: kindsPresent,
      sources: sources,
      total: total,
      rareCount: rareCount,
      lowConfCount: lowConfCount
    };
  }

  function filterAndSortStrokes(catalog, filters) {
    var q = filters.query.trim().toLowerCase();
    var terms = q ? q.split(/\s+/).filter(Boolean) : [];

    var filtered = catalog.strokes.filter(function (s) {
      if (filters.rareOnly && !s.isRare) return false;
      if (filters.kind !== 'all' && s.kind !== filters.kind) return false;
      if (filters.hand !== 'all' && s.hand !== filters.hand) return false;
      if (filters.side !== 'all' && s.side !== filters.side) return false;
      if (filters.confidence !== 'all' && s.confidence !== filters.confidence) return false;
      if (filters.source !== 'all' && s.source !== filters.source) return false;
      if (filters.grip === '2h' && s.twoHanded !== true) return false;
      if (filters.grip === '1h' && s.twoHanded !== false) return false;

      for (var i = 0; i < terms.length; i += 1) {
        if (s.searchText.indexOf(terms[i]) === -1) return false;
      }
      return true;
    });

    filtered.sort(function (a, b) {
      if (filters.sort === 'ground') {
        return Number(b.kind === 'ground') - Number(a.kind === 'ground') ||
          (CONFIDENCE_RANK[b.confidence] || 0) - (CONFIDENCE_RANK[a.confidence] || 0) ||
          a.index - b.index;
      }
      if (filters.sort === 'rare') {
        if (b.rarityScore !== a.rarityScore) return b.rarityScore - a.rarityScore;
        return (a.time || 0) - (b.time || 0);
      }
      if (filters.sort === 'time') {
        var ta = a.time !== null ? a.time : Number.MAX_SAFE_INTEGER;
        var tb = b.time !== null ? b.time : Number.MAX_SAFE_INTEGER;
        if (ta !== tb) return ta - tb;
        return a.index - b.index;
      }
      if (filters.sort === 'source') {
        var cmp = a.source.localeCompare(b.source);
        if (cmp !== 0) return cmp;
        return (a.time || 0) - (b.time || 0);
      }
      if (filters.sort === 'confidence') {
        var cd = (CONFIDENCE_RANK[b.confidence] || 0) - (CONFIDENCE_RANK[a.confidence] || 0);
        if (cd !== 0) return cd;
        return b.rarityScore - a.rarityScore;
      }
      return a.index - b.index;
    });

    return filtered;
  }

  function formatShotHeadline(stroke) {
    var parts = [];
    if (stroke.hand !== 'unknown') parts.push(capitalize(stroke.hand));
    if (stroke.kind !== 'unknown') {
      parts.push((KIND_META[stroke.kind] && KIND_META[stroke.kind].label) || capitalize(stroke.kind));
    }
    if (parts.length === 0) parts.push('Stroke');
    if (stroke.twoHanded === true) parts.push('(2H)');
    else if (stroke.twoHanded === false && stroke.hand === 'backhand') parts.push('(1H)');
    return parts.join(' ');
  }

  function capitalize(str) {
    return str ? str.charAt(0).toUpperCase() + str.slice(1) : '';
  }

  function formatSeconds(sec) {
    if (sec === null || !Number.isFinite(sec)) return '--';
    return sec.toFixed(3) + 's';
  }

  function formatDelta(delta) {
    var sign = delta > 0.0005 ? '+' : delta < -0.0005 ? '-' : '\u00B1';
    if (Math.abs(delta) < 0.0005) return '\u0394t 0.000s';
    return '\u0394t ' + sign + Math.abs(delta).toFixed(3) + 's';
  }

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function makeFlagPill(text, variant) {
    return el('span', 'flag-pill ' + variant, text);
  }

  function renderProvenance(container, stroke, deck) {
    container.textContent = '';
    if (!stroke) return;

    if (stroke.confidence === 'low') {
      var warn = el(
        'div',
        'low-conf-callout',
        '\u26A0 Low-confidence stroke label or timing \u2014 verify contact frame and shot type manually.'
      );
      container.appendChild(warn);
    }

    var grid = el('div', 'prov-grid');

    function addItem(label, valueNode) {
      var wrap = el('div', 'prov-item');
      wrap.appendChild(el('small', '', label));
      wrap.appendChild(valueNode);
      grid.appendChild(wrap);
    }

    if (stroke.player) {
      addItem('Player', el('span', '', stroke.player));
    }
    addItem('Source', el('span', '', stroke.source));
    addItem('Broadcast Time', el('span', '', formatSeconds(stroke.time)));
    addItem('Stroke ID', el('span', '', stroke.id));

    var contactText = stroke.contactExplicit !== null
      ? formatSeconds(stroke.contactExplicit)
      : (deck && deck.duration > 0 ? '~' + formatSeconds(deck.resolvedContact) + ' (est.)' : 'mid-clip (est.)');
    addItem('Clip Contact', el('span', '', contactText));

    var fpsText = stroke.fps + ' fps' + (stroke.fpsExplicit ? '' : ' (default)');
    addItem('Frame Rate', el('span', '', fpsText));

    if (stroke.safeUrl) {
      var link = el('a', '', stroke.safeUrl);
      link.href = stroke.safeUrl;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      link.title = stroke.safeUrl;
      addItem('Provenance URL', link);
    } else if (stroke.rawUrl) {
      addItem('Provenance', el('span', '', stroke.rawUrl));
    }

    container.appendChild(grid);

    if (stroke.notes) {
      container.appendChild(el('div', 'prov-notes', stroke.notes));
    }
  }

  // Shared video deck controller used by both Slot A and Slot B.
  function createDeck(slot, prefix, onStateChange) {
    var card = document.getElementById('deck-' + prefix);
    var video = document.getElementById('video-' + prefix);
    var titleEl = document.getElementById('deck-' + prefix + '-title');
    var metaEl = document.getElementById('deck-' + prefix + '-meta');
    var flagsEl = document.getElementById('deck-' + prefix + '-flags');
    var deltaEl = document.getElementById('deck-' + prefix + '-delta');
    var frameIdxEl = document.getElementById('deck-' + prefix + '-frame-idx');
    var timeEl = document.getElementById('deck-' + prefix + '-time');
    var stateEl = document.getElementById('deck-' + prefix + '-state');
    var overlayEl = document.getElementById('deck-' + prefix + '-overlay');
    var provEl = document.getElementById('deck-' + prefix + '-provenance');

    var deck = {
      slot: slot,
      card: card,
      video: video,
      stroke: null,
      duration: 0,
      resolvedContact: 0,
      ready: false,
      error: false,
      loadToken: 0,

      setVisible: function (visible) {
        card.hidden = !visible;
        if (!visible && !video.paused) {
          video.pause();
        }
      },

      setOverlay: function (visible, heading, subtext) {
        overlayEl.hidden = !visible;
        if (visible) {
          overlayEl.textContent = '';
          var inner = el('div', 'overlay-inner');
          inner.appendChild(el('strong', '', heading));
          inner.appendChild(el('span', '', subtext));
          overlayEl.appendChild(inner);
        }
      },

      updateFlags: function () {
        flagsEl.textContent = '';
        if (!deck.stroke) return;
        var s = deck.stroke;
        if (s.isRare) {
          flagsEl.appendChild(makeFlagPill('Rare \u00B7 ' + s.kindCount + 'x', 'flag-rare'));
        }
        var confClass = s.confidence === 'low' ? 'flag-low' : s.confidence === 'medium' ? 'flag-medium' : 'flag-high';
        var confPrefix = s.confidence === 'low' ? '\u26A0 ' : '';
        flagsEl.appendChild(makeFlagPill(confPrefix + (CONFIDENCE_LABEL[s.confidence] || s.confidence), confClass));
      },

      updateHud: function (deltaT) {
        if (!deck.stroke) {
          deltaEl.textContent = '\u0394t 0.000s';
          deltaEl.classList.remove('is-at-contact');
          frameIdxEl.textContent = '0f';
          timeEl.textContent = '0.000s / 0.000s';
          stateEl.hidden = true;
          return;
        }

        var d = Number.isFinite(deltaT) ? deltaT : 0;
        var atContact = Math.abs(d) < (0.5 / deck.stroke.fps);
        deltaEl.textContent = atContact ? '\u0394t 0.000s \u2022 CONTACT' : formatDelta(d);
        deltaEl.classList.toggle('is-at-contact', atContact);

        var relFrames = Math.round(d * deck.stroke.fps);
        frameIdxEl.textContent = (relFrames > 0 ? '+' : '') + relFrames + 'f';

        var cur = deck.ready ? video.currentTime : 0;
        timeEl.textContent = cur.toFixed(3) + 's / ' + deck.duration.toFixed(3) + 's';

        if (!deck.ready) {
          stateEl.hidden = true;
          return;
        }
        var target = deck.resolvedContact + d;
        if (target < -0.005) {
          stateEl.textContent = 'PRE-CLIP';
          stateEl.hidden = false;
        } else if (target > deck.duration + 0.005) {
          stateEl.textContent = 'CLIP ENDED';
          stateEl.hidden = false;
        } else {
          stateEl.hidden = true;
        }
      },

      seekToDelta: function (deltaT) {
        if (!deck.ready || deck.duration <= 0) {
          deck.updateHud(deltaT);
          return;
        }
        var target = clamp(deck.resolvedContact + deltaT, 0, deck.duration);
        if (Math.abs(video.currentTime - target) > 0.002) {
          video.currentTime = target;
        }
        deck.updateHud(deltaT);
      },

      load: function (stroke, rate, muted) {
        deck.loadToken += 1;
        var token = deck.loadToken;
        deck.stroke = stroke || null;
        deck.duration = 0;
        deck.resolvedContact = 0;
        deck.ready = false;
        deck.error = false;
        video.pause();

        if (!stroke) {
          video.removeAttribute('src');
          video.removeAttribute('poster');
          video.load();
          titleEl.textContent = slot === 'A' ? 'No stroke loaded' : 'No comparison stroke';
          metaEl.textContent = slot === 'A' ? 'Select a stroke from the reference bin' : 'Click "+ B" on any stroke card to compare';
          flagsEl.textContent = '';
          provEl.textContent = '';
          deck.setOverlay(true, slot === 'A' ? 'No clip selected' : 'Compare slot B empty', 'Pick a stroke from the reference bin');
          deck.updateHud(0);
          return;
        }

        titleEl.textContent = formatShotHeadline(stroke);
        metaEl.textContent = [
          stroke.player || null,
          capitalize(stroke.side),
          stroke.source,
          stroke.time !== null ? formatSeconds(stroke.time) : null
        ].filter(Boolean).join(' \u00B7 ');

        deck.updateFlags();
        renderProvenance(provEl, stroke, deck);
        video.muted = muted;
        video.playbackRate = rate;

        if (stroke.poster) {
          video.poster = stroke.poster;
        } else {
          video.removeAttribute('poster');
        }

        if (!stroke.clip) {
          deck.error = true;
          video.removeAttribute('src');
          video.load();
          deck.setOverlay(true, 'No clip path provided', 'Check catalog.js clip entry for ' + stroke.id);
          deck.updateHud(0);
          onStateChange(deck, token);
          return;
        }

        deck.setOverlay(false);
        video.src = stroke.clip;
        video.load();
        deck.updateHud(0);
      }
    };

    function syncMetadata() {
      if (!deck.stroke) return;
      deck.duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
      deck.ready = deck.duration > 0;
      if (!deck.ready) return;
      deck.resolvedContact = deck.stroke.contactExplicit !== null
        ? clamp(deck.stroke.contactExplicit, 0, deck.duration || deck.stroke.contactExplicit)
        : deck.duration * 0.5;
      renderProvenance(provEl, deck.stroke, deck);
      onStateChange(deck, deck.loadToken);
    }

    video.addEventListener('loadedmetadata', syncMetadata);
    video.addEventListener('durationchange', syncMetadata);

    video.addEventListener('error', function () {
      if (!deck.stroke) return;
      deck.ready = false;
      deck.error = true;
      deck.setOverlay(true, 'Clip unavailable', 'Could not load ' + (deck.stroke.clip || 'clip'));
      onStateChange(deck, deck.loadToken);
    });

    return deck;
  }

  function init() {
    var catalog = buildCatalog(window.STROKES);

    var state = {
      mode: 'single',
      slotAId: null,
      slotBId: null,
      filters: {
        query: '',
        kind: 'all',
        hand: 'all',
        grip: 'all',
        side: 'all',
        confidence: 'all',
        source: 'all',
        rareOnly: false,
        sort: 'ground'
      },
      transport: {
        playing: false,
        rate: 1,
        loopMode: 'clip',
        muted: true,
        deltaT: 0,
        lastTickMs: 0,
        rafId: 0
      }
    };

    var dom = {
      datasetStats: document.getElementById('dataset-stats'),
      catalogBanner: document.getElementById('catalog-banner'),
      decksGrid: document.getElementById('decks-grid'),
      modeSingle: document.getElementById('mode-single'),
      modeCompare: document.getElementById('mode-compare'),
      swapDecks: document.getElementById('swap-decks'),
      helpToggle: document.getElementById('help-toggle'),
      shortcutsPanel: document.getElementById('shortcuts-panel'),
      scrubber: document.getElementById('scrubber'),
      contactMarker: document.getElementById('contact-marker'),
      scrubMin: document.getElementById('scrub-min'),
      scrubMax: document.getElementById('scrub-max'),
      btnPlay: document.getElementById('btn-play'),
      btnContact: document.getElementById('btn-contact'),
      btnStepBack5: document.getElementById('btn-step-back5'),
      btnStepBack: document.getElementById('btn-step-back'),
      btnStepFwd: document.getElementById('btn-step-fwd'),
      btnStepFwd5: document.getElementById('btn-step-fwd5'),
      speedBtns: Array.prototype.slice.call(document.querySelectorAll('.speed-btn')),
      btnLoop: document.getElementById('btn-loop'),
      btnMute: document.getElementById('btn-mute'),
      searchInput: document.getElementById('search-input'),
      clearFilters: document.getElementById('clear-filters'),
      btnRareOnly: document.getElementById('btn-rare-only'),
      sortSelect: document.getElementById('sort-select'),
      filterKind: document.getElementById('filter-kind'),
      filterHand: document.getElementById('filter-hand'),
      filterGrip: document.getElementById('filter-grip'),
      filterSide: document.getElementById('filter-side'),
      filterConfidence: document.getElementById('filter-confidence'),
      filterSource: document.getElementById('filter-source'),
      resultsCount: document.getElementById('results-count'),
      strokeList: document.getElementById('stroke-list')
    };

    var deckA = createDeck('A', 'a', onDeckReady);
    var deckB = createDeck('B', 'b', onDeckReady);

    function activeDecks() {
      return state.mode === 'compare' ? [deckA, deckB] : [deckA];
    }

    function computeTimelineBounds() {
      var decks = activeDecks().filter(function (d) { return d.ready && d.duration > 0; });
      if (decks.length === 0) {
        return { min: -2, max: 2, hasMedia: false };
      }
      var min = Infinity;
      var max = -Infinity;
      for (var i = 0; i < decks.length; i += 1) {
        var d = decks[i];
        min = Math.min(min, -d.resolvedContact);
        max = Math.max(max, d.duration - d.resolvedContact);
      }
      if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) {
        return { min: -2, max: 2, hasMedia: false };
      }
      return { min: min, max: max, hasMedia: true };
    }

    function computeLoopBounds(bounds) {
      if (state.transport.loopMode === 'window') {
        var wMin = Math.max(bounds.min, -CONTACT_WINDOW_SEC);
        var wMax = Math.min(bounds.max, CONTACT_WINDOW_SEC);
        if (wMax > wMin + 0.05) return { start: wMin, end: wMax };
      }
      return { start: bounds.min, end: bounds.max };
    }

    function syncScrubberUi() {
      var bounds = computeTimelineBounds();
      dom.scrubber.min = bounds.min.toFixed(3);
      dom.scrubber.max = bounds.max.toFixed(3);
      var clampedDelta = clamp(state.transport.deltaT, bounds.min, bounds.max);
      state.transport.deltaT = clampedDelta;
      dom.scrubber.value = clampedDelta.toFixed(3);

      dom.scrubMin.textContent = (bounds.min >= 0 ? '+' : '') + bounds.min.toFixed(2) + 's';
      dom.scrubMax.textContent = (bounds.max >= 0 ? '+' : '') + bounds.max.toFixed(2) + 's';

      var span = bounds.max - bounds.min;
      var pct = span > 0 ? clamp(((0 - bounds.min) / span) * 100, 0, 100) : 50;
      dom.contactMarker.style.left = pct.toFixed(2) + '%';
    }

    function applyDeltaToActiveDecks(deltaT) {
      var bounds = computeTimelineBounds();
      state.transport.deltaT = clamp(deltaT, bounds.min, bounds.max);
      var decks = activeDecks();
      for (var i = 0; i < decks.length; i += 1) {
        decks[i].seekToDelta(state.transport.deltaT);
      }
      syncScrubberUi();
    }

    function onDeckReady(deck) {
      if (activeDecks().indexOf(deck) === -1) return;
      syncScrubberUi();
      deck.seekToDelta(state.transport.deltaT);
    }

    function pauseAll() {
      state.transport.playing = false;
      if (state.transport.rafId) {
        cancelAnimationFrame(state.transport.rafId);
        state.transport.rafId = 0;
      }
      deckA.video.pause();
      deckB.video.pause();
      dom.btnPlay.textContent = 'Play';
      dom.btnPlay.classList.remove('is-active');
    }

    function playAll() {
      var decks = activeDecks().filter(function (d) { return d.ready && d.duration > 0; });
      if (decks.length === 0) return;

      var bounds = computeTimelineBounds();
      var loop = computeLoopBounds(bounds);
      if (state.transport.deltaT >= loop.end - 0.01 || state.transport.deltaT < loop.start - 0.01) {
        applyDeltaToActiveDecks(loop.start);
      }

      state.transport.playing = true;
      state.transport.lastTickMs = performance.now();
      dom.btnPlay.textContent = 'Pause';
      dom.btnPlay.classList.add('is-active');
      state.transport.rafId = requestAnimationFrame(tickPlayback);
    }

    function tickPlayback(now) {
      if (!state.transport.playing) return;

      var decks = activeDecks().filter(function (d) { return d.ready && d.duration > 0; });
      if (decks.length === 0) {
        pauseAll();
        return;
      }

      var bounds = computeTimelineBounds();
      var loop = computeLoopBounds(bounds);
      var dtSec = Math.min(0.05, Math.max(0, (now - state.transport.lastTickMs) / 1000));
      state.transport.lastTickMs = now;

      // Advance master clock from the first in-bounds advancing deck when available
      // so slow-motion drift or decoder stalls stay locked across A and B.
      var masterDelta = null;
      for (var i = 0; i < decks.length; i += 1) {
        var d = decks[i];
        var v = d.video;
        var expectedTime = d.resolvedContact + state.transport.deltaT;
        if (expectedTime >= 0 && expectedTime <= d.duration && !v.paused && !v.seeking) {
          masterDelta = v.currentTime - d.resolvedContact;
          break;
        }
      }

      var nextDelta = masterDelta !== null
        ? masterDelta
        : state.transport.deltaT + dtSec * state.transport.rate;

      if (nextDelta >= loop.end - 0.005) {
        if (state.transport.loopMode === 'off') {
          applyDeltaToActiveDecks(loop.end);
          pauseAll();
          return;
        }
        nextDelta = loop.start;
        for (var r = 0; r < decks.length; r += 1) {
          decks[r].seekToDelta(nextDelta);
        }
      }

      state.transport.deltaT = clamp(nextDelta, bounds.min, bounds.max);

      for (var j = 0; j < decks.length; j += 1) {
        var deck = decks[j];
        var video = deck.video;
        var targetTime = deck.resolvedContact + state.transport.deltaT;

        if (targetTime < 0) {
          if (!video.paused) video.pause();
          if (video.currentTime > 0.01) video.currentTime = 0;
        } else if (targetTime > deck.duration) {
          if (!video.paused) video.pause();
          if (Math.abs(video.currentTime - deck.duration) > 0.01) video.currentTime = deck.duration;
        } else {
          if (video.playbackRate !== state.transport.rate) {
            video.playbackRate = state.transport.rate;
          }
          var drift = Math.abs(video.currentTime - targetTime);
          var maxDrift = Math.max(0.055, 0.04 * state.transport.rate);
          if (video.paused) {
            if (drift > 0.02) video.currentTime = targetTime;
            video.play().catch(function () {});
          } else if (drift > maxDrift && !video.seeking) {
            video.currentTime = targetTime;
          }
        }
        deck.updateHud(state.transport.deltaT);
      }

      syncScrubberUi();
      state.transport.rafId = requestAnimationFrame(tickPlayback);
    }

    function togglePlay() {
      if (state.transport.playing) pauseAll();
      else playAll();
    }

    function seekToContact() {
      pauseAll();
      applyDeltaToActiveDecks(0);
    }

    function stepFrames(frameCount) {
      pauseAll();
      var primary = (deckA.stroke && deckA) || (deckB.stroke && deckB) || null;
      var fps = primary && primary.stroke ? primary.stroke.fps : DEFAULT_FPS;
      var frameDur = 1 / fps;
      var nextDelta = state.transport.deltaT + frameCount * frameDur;
      if (Math.abs(nextDelta) < frameDur * 0.25) {
        nextDelta = 0;
      }
      applyDeltaToActiveDecks(nextDelta);
    }

    function setRate(rate) {
      state.transport.rate = rate;
      deckA.video.playbackRate = rate;
      deckB.video.playbackRate = rate;
      dom.speedBtns.forEach(function (btn) {
        btn.classList.toggle('is-active', Number(btn.dataset.rate) === rate);
      });
    }

    function cycleLoopMode() {
      var idx = LOOP_MODES.indexOf(state.transport.loopMode);
      state.transport.loopMode = LOOP_MODES[(idx + 1) % LOOP_MODES.length];
      dom.btnLoop.textContent = LOOP_LABELS[state.transport.loopMode];
      dom.btnLoop.classList.toggle('is-active', state.transport.loopMode !== 'off');
    }

    function toggleMute() {
      state.transport.muted = !state.transport.muted;
      deckA.video.muted = state.transport.muted;
      deckB.video.muted = state.transport.muted;
      dom.btnMute.textContent = state.transport.muted ? 'Muted' : 'Audio On';
      dom.btnMute.classList.toggle('is-active', !state.transport.muted);
    }

    function setMode(mode) {
      if (state.mode === mode) return;
      pauseAll();
      state.mode = mode;
      var isCompare = mode === 'compare';
      dom.decksGrid.classList.toggle('is-compare', isCompare);
      dom.decksGrid.classList.toggle('is-single', !isCompare);
      dom.modeSingle.classList.toggle('is-active', !isCompare);
      dom.modeSingle.setAttribute('aria-pressed', String(!isCompare));
      dom.modeCompare.classList.toggle('is-active', isCompare);
      dom.modeCompare.setAttribute('aria-pressed', String(isCompare));
      deckB.setVisible(isCompare);

      if (isCompare && !state.slotBId) {
        var visible = filterAndSortStrokes(catalog, state.filters);
        var candidate = visible.find(function (s) { return s.id !== state.slotAId; }) ||
          catalog.strokes.find(function (s) { return s.id !== state.slotAId; });
        if (candidate) {
          assignSlot('B', candidate.id, { resetDelta: true });
        }
      }

      applyDeltaToActiveDecks(0);
      renderStrokeList();
    }

    function assignSlot(slot, strokeId, opts) {
      var options = opts || {};
      var stroke = strokeId ? catalog.byId[strokeId] || null : null;
      pauseAll();

      if (slot === 'A') {
        state.slotAId = stroke ? stroke.id : null;
        deckA.load(stroke, state.transport.rate, state.transport.muted);
      } else {
        state.slotBId = stroke ? stroke.id : null;
        deckB.load(stroke, state.transport.rate, state.transport.muted);
      }

      if (options.resetDelta !== false) {
        state.transport.deltaT = 0;
      }
      syncScrubberUi();
      renderStrokeList();
    }

    function swapDecks() {
      pauseAll();
      var prevA = state.slotAId;
      var prevB = state.slotBId;
      state.slotAId = prevB;
      state.slotBId = prevA;
      deckA.load(prevB ? catalog.byId[prevB] : null, state.transport.rate, state.transport.muted);
      deckB.load(prevA ? catalog.byId[prevA] : null, state.transport.rate, state.transport.muted);
      state.transport.deltaT = 0;
      syncScrubberUi();
      renderStrokeList();
    }

    function renderDatasetStats() {
      dom.datasetStats.textContent = '';
      var pills = [
        { label: 'Strokes', value: String(catalog.total), cls: '' },
        { label: 'Rare', value: String(catalog.rareCount), cls: 'is-rare' },
        { label: 'Low Conf', value: String(catalog.lowConfCount), cls: catalog.lowConfCount > 0 ? 'is-warn' : '' }
      ];
      pills.forEach(function (p) {
        var pill = el('span', 'stat-pill ' + p.cls);
        pill.appendChild(document.createTextNode(p.label + ' '));
        pill.appendChild(el('strong', '', p.value));
        dom.datasetStats.appendChild(pill);
      });
    }

    function renderChipGroup(container, options, currentVal, onPick) {
      container.textContent = '';
      options.forEach(function (opt) {
        var btn = el('button', 'chip-btn' + (opt.rare ? ' chip-rare' : '') + (currentVal === opt.value ? ' is-active' : ''));
        btn.type = 'button';
        btn.appendChild(document.createTextNode(opt.label));
        if (opt.count !== undefined) {
          btn.appendChild(el('span', 'chip-count', String(opt.count)));
        }
        btn.addEventListener('click', function () {
          onPick(opt.value);
        });
        container.appendChild(btn);
      });
    }

    function renderFilterControls() {
      var kindOpts = [{ value: 'all', label: 'All', count: catalog.total }];
      catalog.kindsPresent.forEach(function (k) {
        var meta = KIND_META[k] || KIND_META.unknown;
        kindOpts.push({
          value: k,
          label: meta.label,
          count: catalog.kindCounts[k],
          rare: k !== 'ground' && k !== 'unknown'
        });
      });
      renderChipGroup(dom.filterKind, kindOpts, state.filters.kind, function (val) {
        state.filters.kind = val;
        if (val !== 'all') state.filters.rareOnly = false;
        updateFiltersUi();
      });

      renderChipGroup(
        dom.filterHand,
        [
          { value: 'all', label: 'All' },
          { value: 'forehand', label: 'FH' },
          { value: 'backhand', label: 'BH' }
        ],
        state.filters.hand,
        function (val) {
          state.filters.hand = val;
          updateFiltersUi();
        }
      );

      renderChipGroup(
        dom.filterGrip,
        [
          { value: 'all', label: 'All' },
          { value: '2h', label: '2H' },
          { value: '1h', label: '1H' }
        ],
        state.filters.grip,
        function (val) {
          state.filters.grip = val;
          updateFiltersUi();
        }
      );

      renderChipGroup(
        dom.filterSide,
        [
          { value: 'all', label: 'All' },
          { value: 'near', label: 'Near' },
          { value: 'far', label: 'Far' }
        ],
        state.filters.side,
        function (val) {
          state.filters.side = val;
          updateFiltersUi();
        }
      );

      renderChipGroup(
        dom.filterConfidence,
        [
          { value: 'all', label: 'All' },
          { value: 'high', label: 'High' },
          { value: 'medium', label: 'Med' },
          { value: 'low', label: 'Low' }
        ],
        state.filters.confidence,
        function (val) {
          state.filters.confidence = val;
          updateFiltersUi();
        }
      );

      dom.btnRareOnly.classList.toggle('is-active', state.filters.rareOnly);
      dom.btnRareOnly.setAttribute('aria-pressed', String(state.filters.rareOnly));

      var hasActive =
        state.filters.query !== '' ||
        state.filters.kind !== 'all' ||
        state.filters.hand !== 'all' ||
        state.filters.grip !== 'all' ||
        state.filters.side !== 'all' ||
        state.filters.confidence !== 'all' ||
        state.filters.source !== 'all' ||
        state.filters.rareOnly;
      dom.clearFilters.hidden = !hasActive;
    }

    function populateSourceSelect() {
      dom.filterSource.textContent = '';
      var allOpt = el('option', '', 'All sources (' + catalog.sources.length + ')');
      allOpt.value = 'all';
      dom.filterSource.appendChild(allOpt);
      catalog.sources.forEach(function (src) {
        var opt = el('option', '', src);
        opt.value = src;
        dom.filterSource.appendChild(opt);
      });
    }

    function buildThumb(stroke) {
      var wrap = el('div', 'thumb-wrap');
      var fallback = el('div', 'thumb-fallback');
      var meta = KIND_META[stroke.kind] || KIND_META.unknown;
      fallback.appendChild(el('span', '', meta.short));
      fallback.appendChild(el('span', '', capitalize(stroke.side)));

      if (stroke.poster) {
        var img = document.createElement('img');
        img.src = stroke.poster;
        img.alt = formatShotHeadline(stroke) + ' poster';
        img.loading = 'lazy';
        img.addEventListener('error', function () {
          img.remove();
          wrap.insertBefore(fallback, wrap.firstChild);
        });
        wrap.appendChild(img);
      } else {
        wrap.appendChild(fallback);
      }

      if (stroke.time !== null) {
        wrap.appendChild(el('span', 'thumb-time', stroke.time.toFixed(2) + 's'));
      }
      return wrap;
    }

    function renderStrokeList() {
      var list = filterAndSortStrokes(catalog, state.filters);
      dom.resultsCount.textContent = list.length + ' of ' + catalog.total + ' strokes';
      dom.strokeList.textContent = '';

      if (catalog.total === 0) {
        dom.strokeList.appendChild(
          el(
            'div',
            'empty-state',
            catalog.hasGlobal
              ? 'window.STROKES is empty. Generate stroke entries into catalog.js to populate the film room.'
              : 'No catalog loaded. Generate references/catalog.js defining window.STROKES = [...].'
          )
        );
        return;
      }

      if (list.length === 0) {
        dom.strokeList.appendChild(el('div', 'empty-state', 'No strokes match the active filters.'));
        return;
      }

      var frag = document.createDocumentFragment();
      list.forEach(function (stroke) {
        var isA = stroke.id === state.slotAId;
        var isB = state.mode === 'compare' && stroke.id === state.slotBId;
        var cardCls = 'stroke-card' +
          (isA ? ' is-slot-a' : '') +
          (isB ? ' is-slot-b' : '') +
          (stroke.confidence === 'low' ? ' is-low-conf' : '');

        var card = el('article', cardCls);
        card.setAttribute('role', 'listitem');
        card.tabIndex = 0;
        card.dataset.id = stroke.id;

        card.appendChild(buildThumb(stroke));

        var body = el('div', 'card-body');
        var top = el('div', 'card-top');
        top.appendChild(el('div', 'card-title', formatShotHeadline(stroke)));

        var badges = el('div', 'card-badges');
        if (stroke.isRare) {
          badges.appendChild(makeFlagPill('Rare', 'flag-rare'));
        }
        if (stroke.confidence === 'low') {
          badges.appendChild(makeFlagPill('\u26A0 Low', 'flag-low'));
        } else if (stroke.confidence === 'medium') {
          badges.appendChild(makeFlagPill('Med', 'flag-medium'));
        }
        top.appendChild(badges);
        body.appendChild(top);

        body.appendChild(
          el(
            'div',
            'card-source',
            [
              stroke.player || null,
              capitalize(stroke.side),
              stroke.source,
              stroke.time !== null ? stroke.time.toFixed(3) + 's' : null
            ].filter(Boolean).join(' \u00B7 ')
          )
        );

        if (stroke.notes) {
          body.appendChild(el('div', 'card-notes', stroke.notes));
        }

        var actions = el('div', 'card-actions');
        actions.appendChild(el('span', 'card-id', stroke.id));

        var btns = el('div', 'card-btns');
        var btnA = el('button', 'mini-btn btn-slot-a' + (isA ? ' is-active' : ''), isA ? 'In A' : 'Load A');
        btnA.type = 'button';
        btnA.addEventListener('click', function (e) {
          e.stopPropagation();
          assignSlot('A', stroke.id);
        });

        var btnB = el('button', 'mini-btn btn-slot-b' + (isB ? ' is-active' : ''), isB ? 'In B' : '+ B');
        btnB.type = 'button';
        btnB.title = 'Load into Comparison Slot B';
        btnB.addEventListener('click', function (e) {
          e.stopPropagation();
          if (state.mode !== 'compare') setMode('compare');
          assignSlot('B', stroke.id);
        });

        btns.appendChild(btnA);
        btns.appendChild(btnB);
        actions.appendChild(btns);
        body.appendChild(actions);
        card.appendChild(body);

        card.addEventListener('click', function () {
          assignSlot('A', stroke.id);
        });
        card.addEventListener('keydown', function (e) {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            assignSlot('A', stroke.id);
          }
        });

        frag.appendChild(card);
      });

      dom.strokeList.appendChild(frag);
    }

    function updateFiltersUi() {
      renderFilterControls();
      renderStrokeList();
    }

    function stepSelectedStroke(dir) {
      var list = filterAndSortStrokes(catalog, state.filters);
      if (list.length === 0) return;
      var currentIdx = list.findIndex(function (s) { return s.id === state.slotAId; });
      var nextIdx = currentIdx === -1 ? 0 : (currentIdx + dir + list.length) % list.length;
      assignSlot('A', list[nextIdx].id);
    }

    function resetAllFilters() {
      state.filters.query = '';
      state.filters.kind = 'all';
      state.filters.hand = 'all';
      state.filters.grip = 'all';
      state.filters.side = 'all';
      state.filters.confidence = 'all';
      state.filters.source = 'all';
      state.filters.rareOnly = false;
      dom.searchInput.value = '';
      dom.filterSource.value = 'all';
      updateFiltersUi();
    }

    // Event bindings
    dom.modeSingle.addEventListener('click', function () { setMode('single'); });
    dom.modeCompare.addEventListener('click', function () { setMode('compare'); });
    dom.swapDecks.addEventListener('click', swapDecks);

    dom.helpToggle.addEventListener('click', function () {
      var next = dom.shortcutsPanel.hidden;
      dom.shortcutsPanel.hidden = !next;
      dom.helpToggle.setAttribute('aria-expanded', String(next));
    });

    dom.scrubber.addEventListener('input', function () {
      pauseAll();
      applyDeltaToActiveDecks(Number(dom.scrubber.value));
    });

    dom.btnPlay.addEventListener('click', togglePlay);
    dom.btnContact.addEventListener('click', seekToContact);
    dom.btnStepBack5.addEventListener('click', function () { stepFrames(-5); });
    dom.btnStepBack.addEventListener('click', function () { stepFrames(-1); });
    dom.btnStepFwd.addEventListener('click', function () { stepFrames(1); });
    dom.btnStepFwd5.addEventListener('click', function () { stepFrames(5); });

    dom.speedBtns.forEach(function (btn) {
      btn.addEventListener('click', function () {
        setRate(Number(btn.dataset.rate));
      });
    });

    dom.btnLoop.addEventListener('click', cycleLoopMode);
    dom.btnMute.addEventListener('click', toggleMute);

    dom.searchInput.addEventListener('input', function () {
      state.filters.query = dom.searchInput.value;
      updateFiltersUi();
    });

    dom.clearFilters.addEventListener('click', resetAllFilters);

    dom.btnRareOnly.addEventListener('click', function () {
      state.filters.rareOnly = !state.filters.rareOnly;
      if (state.filters.rareOnly) state.filters.kind = 'all';
      updateFiltersUi();
    });

    dom.sortSelect.addEventListener('change', function () {
      state.filters.sort = dom.sortSelect.value;
      renderStrokeList();
    });

    dom.filterSource.addEventListener('change', function () {
      state.filters.source = dom.filterSource.value;
      updateFiltersUi();
    });

    document.addEventListener('keydown', function (e) {
      var tag = document.activeElement ? document.activeElement.tagName : '';
      var inInput = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';

      if (e.key === '/' && !inInput) {
        e.preventDefault();
        dom.searchInput.focus();
        dom.searchInput.select();
        return;
      }

      if (e.key === 'Escape' && document.activeElement === dom.searchInput) {
        dom.searchInput.blur();
        return;
      }

      if (inInput) return;

      if (e.code === 'Space') {
        e.preventDefault();
        togglePlay();
      } else if (e.key === 'c' || e.key === 'C') {
        e.preventDefault();
        seekToContact();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        stepFrames(e.shiftKey ? -5 : -1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        stepFrames(e.shiftKey ? 5 : 1);
      } else if (e.key === 'l' || e.key === 'L') {
        e.preventDefault();
        cycleLoopMode();
      } else if (e.key === 'm' || e.key === 'M') {
        e.preventDefault();
        toggleMute();
      } else if (e.key === 'x' || e.key === 'X') {
        e.preventDefault();
        setMode(state.mode === 'compare' ? 'single' : 'compare');
      } else if (e.key === '[') {
        e.preventDefault();
        stepSelectedStroke(-1);
      } else if (e.key === ']') {
        e.preventDefault();
        stepSelectedStroke(1);
      } else if (e.key === '1') {
        setRate(0.1);
      } else if (e.key === '2') {
        setRate(0.25);
      } else if (e.key === '3') {
        setRate(0.5);
      } else if (e.key === '4') {
        setRate(0.75);
      } else if (e.key === '5') {
        setRate(1);
      }
    });

    // Boot
    if (!catalog.hasGlobal) {
      dom.catalogBanner.textContent = 'catalog.js not loaded yet. Generate references/catalog.js with window.STROKES = [...] and reload.';
      dom.catalogBanner.hidden = false;
    }

    renderDatasetStats();
    populateSourceSelect();
    renderFilterControls();

    var initialList = filterAndSortStrokes(catalog, state.filters);
    if (initialList.length > 0) {
      assignSlot('A', initialList[0].id);
    } else {
      deckA.load(null, state.transport.rate, state.transport.muted);
      renderStrokeList();
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
