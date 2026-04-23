//! WiFi 원격조종 웹 서버.
//!
//! 휴대폰/노트북 브라우저로 차를 조종할 수 있게 해주는 axum 서버.
//! - GET  /            : 조종 UI (HTML)
//! - POST /api/command : 명령 전송 (스로틀, 조향, 모드)
//! - WS   /api/ws      : 실시간 텔레메트리 + 명령 양방향
//! - GET  /api/state   : 현재 자동차 상태 JSON

use axum::{
    extract::{ws::{Message, WebSocket}, State, WebSocketUpgrade},
    response::{Html, IntoResponse},
    routing::{get, post},
    Json, Router,
};
use common::{CarState, DriveCommand};
use futures_util::{sink::SinkExt, stream::StreamExt};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::sync::{broadcast, RwLock};
use tower_http::services::ServeDir;
use tracing::{info, warn};

/// 공유 상태 — 모든 핸들러가 접근하는 자동차 상태 + 채널
#[derive(Clone)]
pub struct AppState {
    pub car: Arc<RwLock<CarState>>,
    pub command_tx: broadcast::Sender<DriveCommand>,
    pub state_tx: broadcast::Sender<CarState>,
}

impl AppState {
    pub fn new() -> Self {
        let (command_tx, _) = broadcast::channel(64);
        let (state_tx, _) = broadcast::channel(64);
        Self {
            car: Arc::new(RwLock::new(CarState::default())),
            command_tx,
            state_tx,
        }
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ApiOk { ok: bool }

/// 라우터 빌드
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index_html))
        .route("/api/command", post(post_command))
        .route("/api/state", get(get_state))
        .route("/api/ws", get(ws_handler))
        .nest_service("/static", ServeDir::new("static"))
        .with_state(state)
}

/// 차량과 함께 서버 실행 — car_brain에서 호출
pub async fn run_server(state: AppState, port: u16) -> anyhow::Result<()> {
    let app = build_router(state);
    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    info!("🌐 web_control 서버 시작: http://{}", addr);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

// ============================================================
// 핸들러
// ============================================================

async fn index_html() -> Html<&'static str> {
    Html(include_str!("../static/index.html"))
}

async fn get_state(State(s): State<AppState>) -> Json<CarState> {
    Json(*s.car.read().await)
}

async fn post_command(
    State(s): State<AppState>,
    Json(cmd): Json<DriveCommand>,
) -> Json<ApiOk> {
    let cmd = cmd.clamp();
    let _ = s.command_tx.send(cmd);
    Json(ApiOk { ok: true })
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(s): State<AppState>,
) -> impl IntoResponse {
    ws.on_upgrade(|socket| handle_socket(socket, s))
}

async fn handle_socket(socket: WebSocket, state: AppState) {
    let (mut sender, mut receiver) = socket.split();
    let mut state_rx = state.state_tx.subscribe();

    // 텔레메트리 송신 태스크
    let tx_task = tokio::spawn(async move {
        while let Ok(car_state) = state_rx.recv().await {
            let json = match serde_json::to_string(&car_state) {
                Ok(j) => j,
                Err(e) => { warn!("직렬화 실패: {}", e); continue; }
            };
            if sender.send(Message::Text(json)).await.is_err() {
                break;
            }
        }
    });

    // 명령 수신 태스크
    let command_tx = state.command_tx.clone();
    let rx_task = tokio::spawn(async move {
        while let Some(Ok(msg)) = receiver.next().await {
            if let Message::Text(text) = msg {
                match serde_json::from_str::<DriveCommand>(&text) {
                    Ok(cmd) => { let _ = command_tx.send(cmd.clamp()); }
                    Err(e) => warn!("명령 파싱 실패: {}", e),
                }
            }
        }
    });

    let _ = tokio::try_join!(tx_task, rx_task);
}
