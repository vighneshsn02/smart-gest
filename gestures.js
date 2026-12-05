/**
 * Smart Finger Gesture Recognition Engine
 * Scale-invariant geometric classification on MediaPipe 21-point hand landmarks.
 */

export const DEFAULT_GESTURES = [
  {
    id: 'open_palm',
    name: 'Open Palm',
    emoji: '🖐️',
    pattern: 'All 5 fingers open',
    phrase: 'Hello, I need attention please',
    category: 'core',
  },
  {
    id: 'index_up',
    name: 'One Finger (Yes)',
    emoji: '☝️',
    pattern: 'Index finger up',
    phrase: 'Yes',
    category: 'core',
  },
  {
    id: 'fist',
    name: 'Closed Fist (No)',
    emoji: '✊',
    pattern: 'All fingers closed',
    phrase: 'No',
    category: 'core',
  },
  {
    id: 'peace',
    name: 'Two Fingers',
    emoji: '✌️',
    pattern: 'Index + Middle up',
    phrase: 'Thank you',
    category: 'core',
  },
  {
    id: 'three_fingers',
    name: 'Three Fingers',
    emoji: '🖖',
    pattern: 'Index + Middle + Ring up',
    phrase: 'I need water please',
    category: 'needs',
  },
  {
    id: 'four_fingers',
    name: 'Four Fingers',
    emoji: '🖐️',
    pattern: '4 fingers up, thumb tucked',
    phrase: 'I am hungry, food please',
    category: 'needs',
  },
  {
    id: 'thumbs_up',
    name: 'Thumbs Up',
    emoji: '👍',
    pattern: 'Thumb pointing up',
    phrase: 'I am okay, that is good',
    category: 'feelings',
  },
  {
    id: 'thumbs_down',
    name: 'Thumbs Down',
    emoji: '👎',
    pattern: 'Thumb pointing down',
    phrase: 'I am uncomfortable or in pain',
    category: 'feelings',
  },
  {
    id: 'ok_pinch',
    name: 'OK / Pinch',
    emoji: '👌',
    pattern: 'Thumb & Index touching, 3 up',
    phrase: 'Okay, I understand',
    category: 'core',
  },
  {
    id: 'call_me',
    name: 'Call / Help',
    emoji: '🤙',
    pattern: 'Thumb + Pinky out',
    phrase: 'Please call someone to help me',
    category: 'needs',
  },
  {
    id: 'rock_horns',
    name: 'Index + Pinky',
    emoji: '🤘',
    pattern: 'Index + Pinky up',
    phrase: 'I need to use the restroom',
    category: 'needs',
  },
  {
    id: 'iloveyou',
    name: 'I Love You',
    emoji: '🤟',
    pattern: 'Thumb + Index + Pinky up',
    phrase: 'I love you, thank you for caring',
    category: 'feelings',
  },
  {
    id: 'emergency_sos',
    name: 'Two-Hand SOS',
    emoji: '🆘',
    pattern: 'Both hands open palm',
    phrase: 'Emergency! Please help me immediately!',
    category: 'urgent',
  },
];

function dist(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = (a.z || 0) - (b.z || 0);
  return Math.hypot(dx, dy, dz);
}

function dist2D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function angleDeg(a, b, c) {
  const abx = a.x - b.x;
  const aby = a.y - b.y;
  const cbx = c.x - b.x;
  const cby = c.y - b.y;
  const dot = abx * cbx + aby * cby;
  const mag = Math.hypot(abx, aby) * Math.hypot(cbx, cby);
  if (mag === 0) return 0;
  const cos = Math.max(-1, Math.min(1, dot / mag));
  return (Math.acos(cos) * 180) / Math.PI;
}

/**
 * Computes which fingers are extended on a single 21-landmark hand.
 */
export function getFingerStates(landmarks) {
  if (!landmarks || landmarks.length < 21) return null;

  const wrist = landmarks[0];
  const indexMcp = landmarks[5];
  const middleMcp = landmarks[9];
  const pinkyMcp = landmarks[17];

  // Reference scale: distance from wrist to middle MCP
  const palmSize = Math.max(dist2D(wrist, middleMcp), 0.01);

  const isFingerExtended = (mcpIdx, pipIdx, tipIdx) => {
    const mcp = landmarks[mcpIdx];
    const pip = landmarks[pipIdx];
    const tip = landmarks[tipIdx];
    const tipToWrist = dist2D(tip, wrist);
    const pipToWrist = dist2D(pip, wrist);
    const jointAngle = angleDeg(mcp, pip, tip);
    return tipToWrist > pipToWrist * 1.06 && jointAngle > 125;
  };

  const index = isFingerExtended(5, 6, 8);
  const middle = isFingerExtended(9, 10, 12);
  const ring = isFingerExtended(13, 14, 16);
  const pinky = isFingerExtended(17, 18, 20);

  // Thumb extension: tip is significantly further from pinky MCP & index MCP than IP joint
  const thumbTip = landmarks[4];
  const thumbIp = landmarks[3];
  const thumbMcp = landmarks[2];
  const thumbTipToPinky = dist2D(thumbTip, pinkyMcp);
  const thumbIpToPinky = dist2D(thumbIp, pinkyMcp);
  const thumbTipToIndexMcp = dist2D(thumbTip, indexMcp);
  const thumbAngle = angleDeg(thumbMcp, thumbIp, thumbTip);

  const thumb =
    thumbTipToPinky > thumbIpToPinky * 1.1 &&
    thumbTipToIndexMcp > palmSize * 0.42 &&
    thumbAngle > 130;

  // Pinch distance between thumb tip and index tip
  const pinchRatio = dist2D(thumbTip, landmarks[8]) / palmSize;

  // Vertical direction of thumb (for thumbs up / down)
  const thumbVerticalDelta = (thumbMcp.y - thumbTip.y) / palmSize; // positive = pointing up

  return {
    thumb,
    index,
    middle,
    ring,
    pinky,
    pinchRatio,
    thumbVerticalDelta,
    palmSize,
  };
}

/**
 * Classifies a single hand's landmarks into a gesture ID, or null if ambiguous.
 */
export function classifySingleHand(landmarks) {
  const s = getFingerStates(landmarks);
  if (!s) return null;

  const { thumb, index, middle, ring, pinky, pinchRatio, thumbVerticalDelta } = s;

  // 1. OK / Pinch: thumb & index close together, middle/ring/pinky extended
  if (pinchRatio < 0.34 && middle && ring && pinky) {
    return { id: 'ok_pinch', states: s };
  }

  // 2. Thumbs Up / Thumbs Down: 4 fingers curled, thumb extended vertically
  if (!index && !middle && !ring && !pinky) {
    if (thumbVerticalDelta > 0.42) {
      return { id: 'thumbs_up', states: s };
    }
    if (thumbVerticalDelta < -0.42) {
      return { id: 'thumbs_down', states: s };
    }
    if (!thumb) {
      return { id: 'fist', states: s };
    }
  }

  // 3. Finger-combination gestures
  if (thumb && index && middle && ring && pinky) {
    return { id: 'open_palm', states: s };
  }
  if (!thumb && index && middle && ring && pinky) {
    return { id: 'four_fingers', states: s };
  }
  if (!thumb && index && middle && ring && !pinky) {
    return { id: 'three_fingers', states: s };
  }
  if (!thumb && index && middle && !ring && !pinky) {
    return { id: 'peace', states: s };
  }
  if (!thumb && index && !middle && !ring && !pinky) {
    return { id: 'index_up', states: s };
  }
  if (thumb && !index && !middle && !ring && pinky) {
    return { id: 'call_me', states: s };
  }
  if (!thumb && index && !middle && !ring && pinky) {
    return { id: 'rock_horns', states: s };
  }
  if (thumb && index && !middle && !ring && pinky) {
    return { id: 'iloveyou', states: s };
  }

  return { id: null, states: s };
}

/**
 * Classifies 1 or 2 hands into a gesture ID.
 */
export function classifyHands(allLandmarks) {
  if (!allLandmarks || allLandmarks.length === 0) {
    return { id: null, states: null, handsCount: 0 };
  }

  // Check two-hand emergency SOS: both hands open palm
  if (allLandmarks.length >= 2) {
    const first = classifySingleHand(allLandmarks[0]);
    const second = classifySingleHand(allLandmarks[1]);
    if (first?.id === 'open_palm' && second?.id === 'open_palm') {
      return { id: 'emergency_sos', states: first.states, handsCount: 2 };
    }
  }

  // Otherwise classify primary detected hand
  const primary = classifySingleHand(allLandmarks[0]);
  return {
    id: primary?.id || null,
    states: primary?.states || null,
    handsCount: allLandmarks.length,
  };
}

/**
 * Temporal sliding-window majority smoother to prevent flicker during transitions.
 */
export class GestureSmoother {
  constructor(windowSize = 6, minVotes = 4) {
    this.windowSize = windowSize;
    this.minVotes = minVotes;
    this.history = [];
  }

  push(gestureId) {
    this.history.push(gestureId);
    if (this.history.length > this.windowSize) {
      this.history.shift();
    }

    const counts = new Map();
    for (const id of this.history) {
      if (!id) continue;
      counts.set(id, (counts.get(id) || 0) + 1);
    }

    let bestId = null;
    let bestCount = 0;
    for (const [id, count] of counts.entries()) {
      if (count > bestCount) {
        bestId = id;
        bestCount = count;
      }
    }

    return bestCount >= this.minVotes ? bestId : null;
  }

  reset() {
    this.history = [];
  }
}
