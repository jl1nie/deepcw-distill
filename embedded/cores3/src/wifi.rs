//! Wi-Fi: joining the operator's network, and the setup page (the CoreS3 as an access point
//! serving a form for the network and the radio's account).

use std::sync::mpsc::Sender;

use esp_idf_svc::eventloop::EspSystemEventLoop;
use esp_idf_svc::hal::modem::Modem;
use esp_idf_svc::http::server::{Configuration as HttpConfig, EspHttpServer};
use esp_idf_svc::http::Method;
use esp_idf_svc::io::Write;
use esp_idf_svc::nvs::EspDefaultNvsPartition;
use esp_idf_svc::wifi::{AccessPointConfiguration, AuthMethod, BlockingWifi, ClientConfiguration, Configuration, EspWifi};

use crate::settings::{html_escape, Settings};

pub type Wifi = BlockingWifi<EspWifi<'static>>;

pub fn new(modem: Modem<'static>, sysloop: EspSystemEventLoop, nvs: EspDefaultNvsPartition) -> anyhow::Result<Wifi> {
    Ok(BlockingWifi::wrap(EspWifi::new(modem, sysloop.clone(), Some(nvs))?, sysloop)?)
}

/// Join the network in the settings; returns our address.
pub fn join(wifi: &mut Wifi, s: &Settings) -> anyhow::Result<String> {
    let auth = if s.wifi_pass.is_empty() { AuthMethod::None } else { AuthMethod::WPA2Personal };
    wifi.set_configuration(&Configuration::Client(ClientConfiguration {
        ssid: s.ssid.as_str().try_into().map_err(|_| anyhow::anyhow!("SSID too long"))?,
        password: s.wifi_pass.as_str().try_into().map_err(|_| anyhow::anyhow!("password too long"))?,
        auth_method: auth,
        ..Default::default()
    }))?;
    if !wifi.is_started()? {
        wifi.start()?;
    }
    wifi.connect()?;
    wifi.wait_netif_up()?;
    // no power saving: it delays incoming packets by up to a beacon interval
    // SAFETY: a plain setting of the Wi-Fi driver, started above
    unsafe { esp_idf_svc::sys::esp_wifi_set_ps(esp_idf_svc::sys::wifi_ps_type_t_WIFI_PS_NONE) };
    Ok(wifi.wifi().sta_netif().get_ip_info()?.ip.to_string())
}

const PAGE_HEAD: &str = r#"<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DistillCW setup</title><style>body{font-family:sans-serif;max-width:28em;margin:1em auto;padding:0 1em}
label{display:block;margin-top:.8em}input{width:100%;font-size:1.1em;padding:.3em;box-sizing:border-box}
button{margin-top:1.2em;font-size:1.1em;padding:.5em 1.5em}small{color:#666}</style></head><body>"#;

fn form(s: &Settings) -> String {
    let f = |name: &str, label: &str, value: &str, kind: &str, note: &str| {
        format!(r#"<label>{label} <small>{note}</small><input name="{name}" type="{kind}" value="{}" autocomplete="off"></label>"#, html_escape(value))
    };
    format!(
        "{PAGE_HEAD}<h2>DistillCW setup</h2><form method=post action=/save>
<h3>Wi-Fi network</h3>{}{}
<h3>IC-705 network remote</h3>{}{}{}
<button type=submit>Save and restart</button></form>
<p><small>The radio: MENU, SET, WLAN Set, Remote Settings (network remote on, the user and password); its address under WLAN Set, Connection Settings.</small></p></body></html>",
        f("ssid", "Network name (SSID)", &s.ssid, "text", ""),
        f("wifi_pass", "Password", "", "password", if s.wifi_pass.is_empty() { "" } else { "(saved; leave empty to keep)" }),
        f("radio", "Radio address", &s.radio, "text", "e.g. 192.168.1.20"),
        f("user", "Network user", &s.user, "text", ""),
        f("pass", "Network password", "", "password", if s.pass.is_empty() { "" } else { "(saved; leave empty to keep)" }),
    )
}

/// The setup page: an access point `ssid` with password `key`, a form at 192.168.4.1. Sends
/// `()` on `saved` once new settings are stored (the caller restarts).
pub fn setup(wifi: &mut Wifi, nvs: EspDefaultNvsPartition, ssid: &str, key: &str, saved: Sender<()>) -> anyhow::Result<EspHttpServer<'static>> {
    wifi.set_configuration(&Configuration::AccessPoint(AccessPointConfiguration {
        ssid: ssid.try_into().map_err(|_| anyhow::anyhow!("SSID"))?,
        password: key.try_into().map_err(|_| anyhow::anyhow!("key"))?,
        auth_method: AuthMethod::WPA2Personal,
        channel: 6,
        max_connections: 2,
        ..Default::default()
    }))?;
    wifi.start()?;
    wifi.wait_netif_up()?;
    let mut server = EspHttpServer::new(&HttpConfig { stack_size: 10240, ..Default::default() })?;
    let n1 = nvs.clone();
    server.fn_handler::<anyhow::Error, _>("/", Method::Get, move |req| {
        let s = Settings::load(&n1);
        req.into_ok_response()?.write_all(form(&s).as_bytes())?;
        Ok(())
    })?;
    server.fn_handler::<anyhow::Error, _>("/save", Method::Post, move |mut req| {
        // the form, up to 2 KB
        let mut buf = vec![0u8; 2048];
        let mut len = 0;
        while len < buf.len() {
            match req.read(&mut buf[len..])? {
                0 => break,
                n => len += n,
            }
        }
        buf.truncate(len);
        let mut s = Settings::load(&nvs);
        s.update_from_form(&String::from_utf8_lossy(&buf));
        s.save(&nvs)?;
        let ok = s.complete();
        req.into_ok_response()?.write_all(
            format!(
                "{PAGE_HEAD}<h2>Saved</h2><p>{}</p></body></html>",
                if ok { "DistillCW restarts and connects to the radio." } else { "Some settings are still missing; DistillCW restarts." }
            )
            .as_bytes(),
        )?;
        saved.send(()).ok();
        Ok(())
    })?;
    Ok(server)
}
