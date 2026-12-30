//! Lucid Tauri 2 桌面端主模块：单实例、系统托盘常驻、关闭最小化、全局快捷键、开机自启与本地后端托管

mod backend_manager;

use std::sync::{Arc, Mutex};

use serde::Serialize;
use tauri::menu::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, RunEvent, WindowEvent};
use tauri_plugin_autostart::{MacosLauncher, ManagerExt as AutostartExt};
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};
use tauri_plugin_opener::OpenerExt;

use crate::backend_manager::BackendManager;

struct DesktopRuntimeState {
    backend: Arc<BackendManager>,
    active_shortcut: Mutex<String>,
}

#[derive(Serialize)]
struct DesktopInfoDTO {
    is_desktop: bool,
    backend_url: String,
    managed_backend: bool,
    backend_running: bool,
    shortcut: String,
    autostart_enabled: bool,
    workspace_dir: String,
}

fn show_and_focus_main_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

fn toggle_main_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let is_visible = window.is_visible().unwrap_or(false);
        let is_minimized = window.is_minimized().unwrap_or(false);
        if is_visible && !is_minimized {
            let _ = window.hide();
        } else {
            show_and_focus_main_window(app);
        }
    }
}

#[tauri::command]
fn get_desktop_info(
    app: AppHandle,
    state: tauri::State<'_, DesktopRuntimeState>,
) -> DesktopInfoDTO {
    let autostart_enabled = app.autolaunch().is_enabled().unwrap_or(false);
    let shortcut = state
        .active_shortcut
        .lock()
        .map(|s| s.clone())
        .unwrap_or_default();

    DesktopInfoDTO {
        is_desktop: true,
        backend_url: state.backend.backend_url(),
        managed_backend: state.backend.is_managed(),
        backend_running: state.backend.probe_health(),
        shortcut,
        autostart_enabled,
        workspace_dir: state.backend.workspace_dir().to_string_lossy().to_string(),
    }
}

#[tauri::command]
fn open_workspace_dir(
    app: AppHandle,
    state: tauri::State<'_, DesktopRuntimeState>,
) -> Result<(), String> {
    let dir = state.backend.workspace_dir();
    let _ = std::fs::create_dir_all(&dir);
    app.opener()
        .open_path(dir.to_string_lossy().to_string(), None::<&str>)
        .map_err(|e| format!("打开工作区目录失败：{}", e))
}

#[tauri::command]
fn open_folder_path(app: AppHandle, path: String) -> Result<(), String> {
    let target = std::path::PathBuf::from(path.trim());
    if !target.is_dir() {
        return Err(format!("目标目录不存在：{}", path));
    }
    app.opener()
        .open_path(target.to_string_lossy().to_string(), None::<&str>)
        .map_err(|e| format!("打开目录失败：{}", e))
}

#[tauri::command]
async fn pick_local_folder(app: AppHandle) -> Result<Option<String>, String> {
    let (tx, rx) = std::sync::mpsc::channel();
    app.dialog().file().pick_folder(move |folder| {
        let _ = tx.send(folder.map(|p| p.to_string()));
    });
    rx.recv().map_err(|e| format!("文件夹选择窗口异常：{}", e))
}

#[tauri::command]
fn restart_backend(state: tauri::State<'_, DesktopRuntimeState>) -> Result<String, String> {
    state.backend.restart()
}

#[tauri::command]
fn set_autostart(app: AppHandle, enabled: bool) -> Result<bool, String> {
    let mgr = app.autolaunch();
    if enabled {
        mgr.enable().map_err(|e| format!("开启开机自启失败：{}", e))?;
    } else {
        mgr.disable().map_err(|e| format!("关闭开机自启失败：{}", e))?;
    }
    Ok(mgr.is_enabled().unwrap_or(enabled))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let backend = Arc::new(BackendManager::discover());
    let backend_for_exit = Arc::clone(&backend);

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            show_and_focus_main_window(app);
        }))
        .plugin(tauri_plugin_autostart::init(
            MacosLauncher::LaunchAgent,
            Some(vec!["--minimized"]),
        ))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, _shortcut, event| {
                    if event.state == ShortcutState::Pressed {
                        toggle_main_window(app);
                    }
                })
                .build(),
        )
        .manage(DesktopRuntimeState {
            backend: Arc::clone(&backend),
            active_shortcut: Mutex::new(String::new()),
        })
        .invoke_handler(tauri::generate_handler![
            get_desktop_info,
            open_workspace_dir,
            open_folder_path,
            pick_local_folder,
            restart_backend,
            set_autostart,
        ])
        .setup(|app| {
            let handle = app.handle().clone();
            let state = app.state::<DesktopRuntimeState>();

            // 1. 后台异步探测并托管拉起本地 Python FastAPI 服务（不阻塞首屏渲染）
            let backend_boot = Arc::clone(&state.backend);
            std::thread::spawn(move || {
                if let Err(err) = backend_boot.ensure_started() {
                    eprintln!("[Lucid Desktop] Backend startup note: {}", err);
                }
            });

            // 2. 注册全局唤出快捷键（优先 Alt+Space，被系统/PowerToys 占用时自动回退 Ctrl+Shift+L）
            let mut bound_shortcut = String::new();
            for candidate in ["Alt+Space", "Ctrl+Shift+L"] {
                if handle.global_shortcut().register(candidate).is_ok() {
                    bound_shortcut = candidate.to_string();
                    break;
                }
            }
            if let Ok(mut s) = state.active_shortcut.lock() {
                *s = bound_shortcut;
            }

            // 3. 构建 Windows 系统托盘常驻菜单
            let show_item =
                MenuItem::with_id(app, "show_hide", "显示 / 隐藏 Lucid", true, None::<&str>)?;
            let workspace_item =
                MenuItem::with_id(app, "open_workspace", "打开工作区目录", true, None::<&str>)?;
            let restart_item = MenuItem::with_id(
                app,
                "restart_backend",
                "重启本地后端服务",
                true,
                None::<&str>,
            )?;
            let autostart_now = app.autolaunch().is_enabled().unwrap_or(false);
            let autostart_item = CheckMenuItem::with_id(
                app,
                "toggle_autostart",
                "开机自动启动",
                true,
                autostart_now,
                None::<&str>,
            )?;
            let sep1 = PredefinedMenuItem::separator(app)?;
            let sep2 = PredefinedMenuItem::separator(app)?;
            let quit_item = MenuItem::with_id(app, "quit", "退出 Lucid", true, None::<&str>)?;

            let tray_menu = Menu::with_items(
                app,
                &[
                    &show_item,
                    &sep1,
                    &workspace_item,
                    &restart_item,
                    &autostart_item,
                    &sep2,
                    &quit_item,
                ],
            )?;

            let autostart_item_clone = autostart_item.clone();
            let mut tray_builder = TrayIconBuilder::with_id("lucid-tray")
                .tooltip("Lucid · 透明可观测 AI 管家")
                .menu(&tray_menu)
                .show_menu_on_left_click(false)
                .on_menu_event(move |app_handle, event| match event.id.as_ref() {
                    "show_hide" => toggle_main_window(app_handle),
                    "open_workspace" => {
                        let st = app_handle.state::<DesktopRuntimeState>();
                        let dir = st.backend.workspace_dir();
                        let _ = std::fs::create_dir_all(&dir);
                        let _ = app_handle
                            .opener()
                            .open_path(dir.to_string_lossy().to_string(), None::<&str>);
                    }
                    "restart_backend" => {
                        let st = app_handle.state::<DesktopRuntimeState>();
                        let backend_ref = Arc::clone(&st.backend);
                        std::thread::spawn(move || {
                            let _ = backend_ref.restart();
                        });
                    }
                    "toggle_autostart" => {
                        let mgr = app_handle.autolaunch();
                        let next_state = !mgr.is_enabled().unwrap_or(false);
                        let result = if next_state {
                            mgr.enable()
                        } else {
                            mgr.disable()
                        };
                        if result.is_ok() {
                            let _ = autostart_item_clone.set_checked(next_state);
                        }
                    }
                    "quit" => {
                        let st = app_handle.state::<DesktopRuntimeState>();
                        st.backend.stop();
                        app_handle.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        toggle_main_window(tray.app_handle());
                    }
                });

            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            tray_builder.build(app)?;

            // 若由开机自启带 `--minimized` 启动，则静默驻留托盘
            if std::env::args().any(|a| a == "--minimized") {
                if let Some(w) = app.get_webview_window("main") {
                    let _ = w.hide();
                }
            }

            Ok(())
        })
        .on_window_event(|window, event| {
            // 关闭窗口时最小化隐藏至系统托盘，保持后台常驻
            if let WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building Lucid Tauri desktop application");

    app.run(move |_app_handle, event| {
        if let RunEvent::Exit = event {
            backend_for_exit.stop();
        }
    });
}
