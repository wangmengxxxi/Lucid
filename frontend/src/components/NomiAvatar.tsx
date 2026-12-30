/** 蔚来 NOMI 风格黑白质感动态 AI 头像：自然眨眼、随机张望、鼠标跟随、悬停/点击眯眼微笑、思考态光环 */

import React, { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";

export type NomiMood = "idle" | "thinking" | "happy";

interface NomiAvatarProps {
  /** 像素尺寸（直径） */
  size?: number;
  /** 情绪状态：idle 待机眨眼 / thinking 思考扫视+光环 / happy 眯眼微笑 */
  mood?: NomiMood;
  /** 是否允许鼠标悬停或点击触发微笑互动 */
  interactive?: boolean;
  /** 是否让视线轻微跟随全局鼠标移动（适合首页大头像） */
  trackCursor?: boolean;
  className?: string;
}

export const NomiAvatar: React.FC<NomiAvatarProps> = ({
  size = 34,
  mood = "idle",
  interactive = true,
  trackCursor = false,
  className = "",
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [isBlinking, setIsBlinking] = useState(false);
  const [isHovered, setIsHovered] = useState(false);
  const [tapHappy, setTapHappy] = useState(false);
  const [gaze, setGaze] = useState<{ x: number; y: number }>({ x: 0, y: 0 });

  const effectiveMood: NomiMood =
    interactive && (isHovered || tapHappy) ? "happy" : mood;

  // 1. 自然随机眨眼循环（含偶发可爱的双眨眼）
  useEffect(() => {
    let alive = true;
    let timerId: number | null = null;

    const triggerBlink = (doubleChance = true) => {
      if (!alive) return;
      setIsBlinking(true);
      window.setTimeout(() => {
        if (!alive) return;
        setIsBlinking(false);
        if (doubleChance && Math.random() < 0.24) {
          window.setTimeout(() => {
            if (!alive) return;
            setIsBlinking(true);
            window.setTimeout(() => {
              if (alive) setIsBlinking(false);
            }, 125);
          }, 130);
        }
      }, 135);
    };

    const scheduleNext = () => {
      const delay = 2500 + Math.random() * 3000;
      timerId = window.setTimeout(() => {
        triggerBlink(true);
        scheduleNext();
      }, delay);
    };

    scheduleNext();
    return () => {
      alive = false;
      if (timerId) window.clearTimeout(timerId);
    };
  }, []);

  // 2. 待机/思考时的微视线移动（未开启光标跟随或思考中）
  useEffect(() => {
    if (trackCursor && effectiveMood === "idle") return;

    if (effectiveMood === "happy") {
      setGaze({ x: 0, y: -0.6 });
      return;
    }

    if (effectiveMood === "thinking") {
      const poses = [
        { x: -3.2, y: -1.8 },
        { x: 3.2, y: -1.8 },
        { x: 0, y: -2.4 },
        { x: -2.2, y: -1.0 },
        { x: 2.2, y: -1.0 },
      ];
      let idx = 0;
      setGaze(poses[0]);
      const id = window.setInterval(() => {
        idx = (idx + 1) % poses.length;
        setGaze(poses[idx]);
      }, 780);
      return () => window.clearInterval(id);
    }

    // idle 偶尔轻轻左顾右盼
    let alive = true;
    let timerId: number | null = null;
    const wander = () => {
      const delay = 2200 + Math.random() * 2800;
      timerId = window.setTimeout(() => {
        if (!alive) return;
        const r = Math.random();
        if (r < 0.45) {
          setGaze({ x: 0, y: 0 });
        } else {
          setGaze({
            x: (Math.random() - 0.5) * 4.4,
            y: (Math.random() - 0.5) * 2.4,
          });
        }
        wander();
      }, delay);
    };
    wander();
    return () => {
      alive = false;
      if (timerId) window.clearTimeout(timerId);
    };
  }, [effectiveMood, trackCursor]);

  // 3. 首页大头像支持丝滑视线跟随鼠标
  useEffect(() => {
    if (!trackCursor) return;
    const onMove = (e: MouseEvent) => {
      const el = hostRef.current;
      if (!el || effectiveMood !== "idle") return;
      const rect = el.getBoundingClientRect();
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height / 2;
      const dx = e.clientX - cx;
      const dy = e.clientY - cy;
      const dist = Math.hypot(dx, dy) || 1;
      const strength = Math.min(1, dist / 240);
      setGaze({
        x: (dx / dist) * 4.2 * strength,
        y: (dy / dist) * 2.8 * strength,
      });
    };
    window.addEventListener("mousemove", onMove, { passive: true });
    return () => window.removeEventListener("mousemove", onMove);
  }, [effectiveMood, trackCursor]);

  const handleClick = () => {
    if (!interactive) return;
    setTapHappy(true);
    window.setTimeout(() => setTapHappy(false), 1150);
  };

  const uid = useRef(`nomi_${Math.random().toString(36).slice(2, 8)}`).current;
  const isHappy = effectiveMood === "happy";
  const isThinking = effectiveMood === "thinking";

  return (
    <motion.div
      ref={hostRef}
      onMouseEnter={() => interactive && setIsHovered(true)}
      onMouseLeave={() => interactive && setIsHovered(false)}
      onClick={handleClick}
      animate={
        isHappy
          ? { rotate: [0, -7, 5, 0], scale: [1, 1.06, 1] }
          : isThinking
          ? { rotate: [0, -2.5, 2.5, 0], scale: 1 }
          : { rotate: 0, scale: 1 }
      }
      transition={
        isThinking
          ? { repeat: Infinity, duration: 2.8, ease: "easeInOut" }
          : { duration: 0.45, ease: [0.22, 1, 0.36, 1] }
      }
      style={{ width: size, height: size }}
      className={`relative inline-flex items-center justify-center rounded-full shrink-0 select-none ${
        interactive ? "cursor-pointer" : ""
      } ${className}`}
      aria-label="Lucid NOMI 助手"
    >
      {/* 思考态外圈柔和白银扫描光环 */}
      {isThinking && (
        <motion.span
          animate={{ rotate: 360 }}
          transition={{ repeat: Infinity, duration: 2.2, ease: "linear" }}
          className="pointer-events-none absolute -inset-[2px] rounded-full"
          style={{
            background:
              "conic-gradient(from 0deg, transparent 0deg, rgba(161,161,170,0.85) 95deg, transparent 190deg)",
            WebkitMask: "radial-gradient(farthest-side, transparent calc(100% - 2px), #000 calc(100% - 1px))",
            mask: "radial-gradient(farthest-side, transparent calc(100% - 2px), #000 calc(100% - 1px))",
          }}
        />
      )}

      {/* NOMI 哑光黑曜石曲面头盔 + 发光极简白眼 OLED 屏 */}
      <svg
        viewBox="0 0 64 64"
        width={size}
        height={size}
        className="block overflow-visible"
      >
        <defs>
          {/* 3D 曲面哑光黑曜石球体 */}
          <radialGradient id={`${uid}_shell`} cx="35%" cy="26%" r="72%">
            <stop offset="0%" stopColor="#323238" />
            <stop offset="48%" stopColor="#141418" />
            <stop offset="100%" stopColor="#070709" />
          </radialGradient>

          {/* 顶部曲面玻璃反光高光 */}
          <linearGradient id={`${uid}_gloss`} x1="0%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor="#ffffff" stopOpacity="0.28" />
            <stop offset="100%" stopColor="#ffffff" stopOpacity="0" />
          </linearGradient>

          {/* OLED 眼睛轻微柔光 */}
          <filter id={`${uid}_glow`} x="-35%" y="-35%" width="170%" height="170%">
            <feGaussianBlur stdDeviation="1.15" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* 外壳底座阴影与金属细边 */}
        <circle
          cx="32"
          cy="32"
          r="30.5"
          fill={`url(#${uid}_shell)`}
          stroke="rgba(255,255,255,0.22)"
          strokeWidth="1.2"
          style={{
            filter: "drop-shadow(0 6px 14px rgba(0, 0, 0, 0.24))",
          }}
        />

        {/* 内嵌纯黑 OLED 视窗圆盘 */}
        <circle
          cx="32"
          cy="32.8"
          r="25.2"
          fill="#09090b"
          stroke="rgba(255,255,255,0.08)"
          strokeWidth="0.8"
        />

        {/* 曲面微玻璃高光弧 */}
        <ellipse cx="32" cy="17.5" rx="18" ry="8.5" fill={`url(#${uid}_gloss)`} />

        {/* 表情五官组（跟随 gaze 视线平滑移动） */}
        <motion.g
          animate={{ x: gaze.x, y: gaze.y }}
          transition={{ type: "spring", stiffness: 220, damping: 20 }}
          filter={`url(#${uid}_glow)`}
        >
          {isHappy ? (
            /* 微笑眯眼状态：经典 NOMI 弯月笑眼 ^ ^ + 俏皮微弧嘴 */
            <>
              <motion.path
                d="M 18.2 33.2 Q 23.2 26.2 28.2 33.2"
                fill="none"
                stroke="#ffffff"
                strokeWidth="3.4"
                strokeLinecap="round"
                initial={{ pathLength: 0.4, opacity: 0.6 }}
                animate={{ pathLength: 1, opacity: 1 }}
                transition={{ duration: 0.2 }}
              />
              <motion.path
                d="M 35.8 33.2 Q 40.8 26.2 45.8 33.2"
                fill="none"
                stroke="#ffffff"
                strokeWidth="3.4"
                strokeLinecap="round"
                initial={{ pathLength: 0.4, opacity: 0.6 }}
                animate={{ pathLength: 1, opacity: 1 }}
                transition={{ duration: 0.2 }}
              />
              <path
                d="M 28.8 40.4 Q 32 43.4 35.2 40.4"
                fill="none"
                stroke="#ffffff"
                strokeWidth="2.1"
                strokeLinecap="round"
                opacity="0.9"
              />
            </>
          ) : (
            /* 常态 / 思考态：经典 NOMI 竖椭圆胶囊发光双眼 + 自动眨眼压缩 */
            <>
              <motion.rect
                x="19.8"
                y={isThinking ? 26.2 : 24.4}
                width="6.8"
                height={isThinking ? 11.4 : 14.4}
                rx="3.4"
                fill="#ffffff"
                style={{ transformOrigin: "23.2px 31.6px" }}
                animate={{
                  scaleY: isBlinking ? 0.1 : isThinking ? [1, 0.86, 1] : 1,
                }}
                transition={
                  isBlinking
                    ? { duration: 0.11, ease: "easeInOut" }
                    : isThinking
                    ? { repeat: Infinity, duration: 1.4, ease: "easeInOut" }
                    : { duration: 0.14 }
                }
              />
              <motion.rect
                x="37.4"
                y={isThinking ? 26.2 : 24.4}
                width="6.8"
                height={isThinking ? 11.4 : 14.4}
                rx="3.4"
                fill="#ffffff"
                style={{ transformOrigin: "40.8px 31.6px" }}
                animate={{
                  scaleY: isBlinking ? 0.1 : isThinking ? [0.86, 1, 0.86] : 1,
                }}
                transition={
                  isBlinking
                    ? { duration: 0.11, ease: "easeInOut" }
                    : isThinking
                    ? { repeat: Infinity, duration: 1.4, ease: "easeInOut" }
                    : { duration: 0.14 }
                }
              />

              {/* 思考态底部轻微呼吸小点；常态极简留白或微弧 */}
              {isThinking ? (
                <motion.circle
                  cx="32"
                  cy="42.5"
                  r="1.9"
                  fill="#ffffff"
                  animate={{ opacity: [0.35, 1, 0.35], scale: [0.85, 1.15, 0.85] }}
                  transition={{ repeat: Infinity, duration: 1.1, ease: "easeInOut" }}
                />
              ) : (
                <path
                  d="M 29.6 42.2 Q 32 43.8 34.4 42.2"
                  fill="none"
                  stroke="#ffffff"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  opacity="0.55"
                />
              )}
            </>
          )}
        </motion.g>
      </svg>
    </motion.div>
  );
};
