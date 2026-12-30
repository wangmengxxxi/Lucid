//! Lucid 本地 Python 后端进程生命周期管理器（探活复用、无黑框拉起、日志重定向与退出清理）

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub struct BackendManager {
    project_root: PathBuf,
    host: String,
    port: u16,
    child: Mutex<Option<Child>>,
    managed: Mutex<bool>,
}

impl BackendManager {
    pub fn discover() -> Self {
        let project_root = Self::locate_project_root();
        let (host, port) = Self::read_host_port(&project_root);
        Self {
            project_root,
            host,
            port,
            child: Mutex::new(None),
            managed: Mutex::new(false),
        }
    }

    pub fn backend_url(&self) -> String {
        let connect_host = if self.host == "0.0.0.0" || self.host == "::" || self.host.is_empty() {
            "127.0.0.1"
        } else {
            self.host.as_str()
        };
        format!("http://{}:{}", connect_host, self.port)
    }

    pub fn workspace_dir(&self) -> PathBuf {
        self.project_root.join("workspace")
    }

    pub fn is_managed(&self) -> bool {
        *self.managed.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// 轻量 TCP HTTP 探活 `/api/health`（零额外 HTTP 依赖，毫秒级响应）
    pub fn probe_health(&self) -> bool {
        let connect_host = if self.host == "0.0.0.0" || self.host == "::" || self.host.is_empty() {
            "127.0.0.1"
        } else {
            self.host.as_str()
        };
        let addr_str = format!("{}:{}", connect_host, self.port);
        let Ok(addr) = addr_str.parse::<SocketAddr>() else {
            return false;
        };
        let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(450)) else {
            return false;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_millis(600)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(600)));
        let req = format!(
            "GET /api/health HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            addr_str
        );
        if stream.write_all(req.as_bytes()).is_err() {
            return false;
        }
        let mut buf = [0u8; 160];
        let Ok(n) = stream.read(&mut buf) else {
            return false;
        };
        let head = String::from_utf8_lossy(&buf[..n]);
        head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
    }

    /// 若本地后端尚未在线，自动在后台无黑框拉起 `python -m lucid.main`
    pub fn ensure_started(&self) -> Result<String, String> {
        if self.probe_health() {
            return Ok(format!("已连接现存本地后端 {}", self.backend_url()));
        }

        let mut guard = self.child.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.as_mut() {
            if let Ok(None) = existing.try_wait() {
                return Ok("本地 Lucid 后端正在启动中…".to_string());
            }
            *guard = None;
        }

        let backend_dir = self.project_root.join("backend");
        if !backend_dir.join("lucid").join("main.py").is_file() {
            return Err(format!(
                "未找到 Lucid 后端源码目录：{}（可设置环境变量 LUCID_HOME 指向项目根目录）",
                backend_dir.display()
            ));
        }

        let python_bin = Self::locate_python(&backend_dir);
        let logs_dir = self.workspace_dir().join("logs");
        let _ = fs::create_dir_all(&logs_dir);
        let log_path = logs_dir.join("desktop-backend.log");

        let mut cmd = Command::new(&python_bin);
        cmd.args(["-m", "lucid.main"])
            .current_dir(&backend_dir)
            .env("LUCID_ENV", "production")
            .env("PYTHONUTF8", "1")
            .env("PYTHONIOENCODING", "utf-8");

        if let Ok(log_file) = OpenOptions::new().create(true).append(true).open(&log_path) {
            if let Ok(err_file) = log_file.try_clone() {
                cmd.stdout(Stdio::from(log_file))
                    .stderr(Stdio::from(err_file));
            } else {
                cmd.stdout(Stdio::null()).stderr(Stdio::null());
            }
        } else {
            cmd.stdout(Stdio::null()).stderr(Stdio::null());
        }

        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let spawned = cmd.spawn().map_err(|e| {
            format!(
                "拉起本地后端失败（python={}）：{}",
                python_bin.display(),
                e
            )
        })?;

        *guard = Some(spawned);
        *self.managed.lock().unwrap_or_else(|e| e.into_inner()) = true;
        Ok(format!(
            "已托管启动本地后端（{}），日志写入 {}",
            self.backend_url(),
            log_path.display()
        ))
    }

    /// 优雅终止由桌面壳托管启动的 Python 后端子进程（不误杀用户手动启动的外部后端）
    pub fn stop(&self) {
        let mut guard = self.child.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        *self.managed.lock().unwrap_or_else(|e| e.into_inner()) = false;
    }

    /// 重启托管后端服务
    pub fn restart(&self) -> Result<String, String> {
        self.stop();
        std::thread::sleep(Duration::from_millis(350));
        self.ensure_started()
    }

    fn locate_project_root() -> PathBuf {
        if let Ok(env_root) = std::env::var("LUCID_HOME") {
            let candidate = PathBuf::from(env_root.trim());
            if candidate.join("backend").join("lucid").join("main.py").is_file() {
                return candidate;
            }
        }

        if let Ok(exe) = std::env::current_exe() {
            for ancestor in exe.ancestors().skip(1) {
                if ancestor.join("backend").join("lucid").join("main.py").is_file() {
                    return ancestor.to_path_buf();
                }
            }
        }

        // 编译期工作区锚点兜底（安装版 exe 运行在 %LOCALAPPDATA% 时仍能精准定位本机 Lucid 仓库与 .venv）
        let compile_time_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        if compile_time_root
            .join("backend")
            .join("lucid")
            .join("main.py")
            .is_file()
        {
            return compile_time_root;
        }

        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    }

    fn locate_python(backend_dir: &Path) -> PathBuf {
        let candidates = [
            backend_dir.join(".venv").join("Scripts").join("python.exe"),
            backend_dir.join("venv").join("Scripts").join("python.exe"),
            backend_dir.join(".venv").join("bin").join("python"),
        ];
        for path in candidates {
            if path.is_file() {
                return path;
            }
        }
        PathBuf::from("python")
    }

    fn read_host_port(project_root: &Path) -> (String, u16) {
        let mut host = "127.0.0.1".to_string();
        let mut port: u16 = 8765;

        let env_path = project_root.join("backend").join(".env");
        if let Ok(raw) = fs::read_to_string(env_path) {
            for line in raw.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = trimmed.split_once('=') {
                    let key = k.trim();
                    let val = v.trim().trim_matches('"').trim_matches('\'');
                    if key == "LUCID_HOST" && !val.is_empty() {
                        host = val.to_string();
                    } else if key == "LUCID_PORT" {
                        if let Ok(p) = val.parse::<u16>() {
                            port = p;
                        }
                    }
                }
            }
        }
        (host, port)
    }
}
