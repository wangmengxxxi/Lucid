/** Lucid 极简 Codex 对话工作台主壳层（左栏对话列表 + 主对话窗口 + 按需透明详情抽屉 + 悬浮管家设置弹窗） */

import React, { useEffect } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ChatWorkspace } from "./components/ChatWorkspace";
import { SettingsModal } from "./components/SettingsModal";
import { Sidebar } from "./components/Sidebar";
import { ToastStack } from "./components/ToastStack";
import { XRayPanel } from "./components/XRayPanel";
import { useLucidStore } from "./store/useLucidStore";

export const App: React.FC = () => {
  const { sidebarOpen, inspectorOpen, initApp, refreshGlobalBadges } =
    useLucidStore();

  useEffect(() => {
    void initApp();
    const timer = window.setInterval(() => {
      void refreshGlobalBadges();
    }, 15000);
    return () => window.clearInterval(timer);
  }, [initApp, refreshGlobalBadges]);

  return (
    <div className="lucid-ambient-bg w-screen h-screen overflow-hidden p-3 flex gap-3">
      {/* 左栏：极简悬浮对话侧栏 */}
      <AnimatePresence initial={false}>
        {sidebarOpen && (
          <motion.div
            key="sidebar"
            initial={{ width: 0, opacity: 0, x: -16 }}
            animate={{ width: 248, opacity: 1, x: 0 }}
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

      {/* 右栏：默认完全收起，仅在点击思考过程或引用文件时按需滑出 */}
      <AnimatePresence initial={false}>
        {inspectorOpen && (
          <motion.div
            key="inspector"
            initial={{ width: 0, opacity: 0, x: 24 }}
            animate={{ width: 384, opacity: 1, x: 0 }}
            exit={{ width: 0, opacity: 0, x: 24 }}
            transition={{ type: "spring", stiffness: 360, damping: 32 }}
            className="h-full shrink-0 overflow-hidden hidden lg:block"
          >
            <XRayPanel />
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
