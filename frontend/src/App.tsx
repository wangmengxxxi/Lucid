/** Lucid 极简 Codex 对话工作台主壳层（左栏项目侧栏 + 主对话窗口 + 可拖拽调宽的透明审计台 + 悬浮管家设置弹窗） */

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ChatWorkspace } from "./components/ChatWorkspace";
import { SettingsModal } from "./components/SettingsModal";
import { Sidebar } from "./components/Sidebar";
import { ToastStack } from "./components/ToastStack";
import { XRayPanel } from "./components/XRayPanel";
import {
  INSPECTOR_DEFAULT_WIDTH,
  INSPECTOR_MAX_WIDTH,
  INSPECTOR_MIN_WIDTH,
  useLucidStore,
} from "./store/useLucidStore";
import { desktopBridge } from "./utils/desktop";

export const App: React.FC = () => {
  const {
    sidebarOpen,
    inspectorOpen,
    inspectorWidth,
    setInspectorWidth,
    health,
    initApp,
    refreshGlobalBadges,
  } = useLucidStore();

  const [isResizingInspector, setIsResizingInspector] = useState(false);
  const dragStartXRef = useRef(0);
  const dragStartWidthRef = useRef(inspectorWidth);

  useEffect(() => {
    let cancelled = false;
    const bootstrap = async () => {
      // 桌面端先读取 Rust 壳注入的后端地址，再拉取会话与状态
      if (desktopBridge.isDesktop()) {
        await desktopBridge.getInfo();
      }
      if (!cancelled) {
        await initApp();
      }
    };
    void bootstrap();

    const timer = window.setInterval(() => {
      void refreshGlobalBadges();
    }, 15000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [initApp, refreshGlobalBadges]);

  // 桌面端首次冷启动时 Python 后端可能仍在拉起，短轮询直至连通并自动初始化会话
  useEffect(() => {
    if (!desktopBridge.isDesktop() || health?.database_connected) return;
    const retryTimer = window.setInterval(() => {
      void initApp();
    }, 2000);
    return () => window.clearInterval(retryTimer);
  }, [health?.database_connected, initApp]);

  // 右侧透明审计台左边缘拖拽调宽
  const handleStartResize = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      e.preventDefault();
      dragStartXRef.current = e.clientX;
      dragStartWidthRef.current = inspectorWidth;
      setIsResizingInspector(true);
    },
    [inspectorWidth]
  );

  useEffect(() => {
    if (!isResizingInspector) return;
    const prevCursor = document.body.style.cursor;
    const prevSelect = document.body.style.userSelect;
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";

    const onMouseMove = (e: MouseEvent) => {
      const deltaX = dragStartXRef.current - e.clientX;
      const dynamicMax = Math.max(
        INSPECTOR_MIN_WIDTH,
        Math.min(INSPECTOR_MAX_WIDTH, window.innerWidth - (sidebarOpen ? 640 : 400))
      );
      const nextWidth = Math.max(
        INSPECTOR_MIN_WIDTH,
        Math.min(dynamicMax, dragStartWidthRef.current + deltaX)
      );
      setInspectorWidth(nextWidth);
    };

    const onMouseUp = () => {
      setIsResizingInspector(false);
    };

    window.addEventListener("mousemove", onMouseMove);
    window.addEventListener("mouseup", onMouseUp);
    return () => {
      document.body.style.cursor = prevCursor;
      document.body.style.userSelect = prevSelect;
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mouseup", onMouseUp);
    };
  }, [isResizingInspector, setInspectorWidth, sidebarOpen]);

  return (
    <div className="lucid-ambient-bg w-screen h-screen overflow-hidden p-3 flex gap-3">
      {/* 左栏：类 Codex 项目文件夹与对话侧栏 */}
      <AnimatePresence initial={false}>
        {sidebarOpen && (
          <motion.div
            key="sidebar"
            initial={{ width: 0, opacity: 0, x: -16 }}
            animate={{ width: 260, opacity: 1, x: 0 }}
            exit={{ width: 0, opacity: 0, x: -16 }}
            transition={{ type: "spring", stiffness: 360, damping: 32 }}
            className="h-full shrink-0 overflow-hidden"
          >
            <Sidebar />
          </motion.div>
        )}
      </AnimatePresence>

      {/* 中栏：宽阔通透的 Codex 主对话画布 */}
      <ChatWorkspace />

      {/* 右栏：支持边缘拖拽调宽的透明审计台 */}
      <AnimatePresence initial={false}>
        {inspectorOpen && (
          <motion.div
            key="inspector"
            initial={{ width: 0, opacity: 0, x: 24 }}
            animate={{ width: inspectorWidth, opacity: 1, x: 0 }}
            exit={{ width: 0, opacity: 0, x: 24 }}
            transition={
              isResizingInspector
                ? { duration: 0 }
                : { type: "spring", stiffness: 360, damping: 32 }
            }
            className="relative h-full shrink-0 hidden lg:flex items-stretch"
          >
            {/* 边缘拖拽调宽手柄 */}
            <div
              onMouseDown={handleStartResize}
              onDoubleClick={() => setInspectorWidth(INSPECTOR_DEFAULT_WIDTH)}
              title="左右拖拽调整透明审计台宽度（双击恢复默认）"
              className="group absolute -left-2.5 top-6 bottom-6 w-3.5 z-20 cursor-col-resize flex items-center justify-center"
            >
              <span
                className={`w-[3px] rounded-full transition-all duration-150 ${
                  isResizingInspector
                    ? "h-24 bg-[var(--accent)] opacity-90"
                    : "h-12 bg-[var(--text-tertiary)] opacity-25 group-hover:h-20 group-hover:bg-[var(--accent)] group-hover:opacity-80"
                }`}
              />
            </div>

            <div className="w-full h-full overflow-hidden">
              <XRayPanel />
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* 悬浮 iOS 管家设置弹窗 */}
      <SettingsModal />

      {/* 悬浮轻量提示 */}
      <ToastStack />
    </div>
  );
};

export default App;
