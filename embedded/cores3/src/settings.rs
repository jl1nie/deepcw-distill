//! The settings kept in NVS: the Wi-Fi network and the IC-705's address and network-remote
//! account. Entered on the setup page (`wifi::setup`), never compiled in.

use esp_idf_svc::nvs::{EspNvs, EspNvsPartition, NvsDefault};

const NS: &str = "distillcw";
const KEYS: [&str; 5] = ["ssid", "wifi_pass", "radio", "user", "pass"];

#[derive(Clone, Default)]
pub struct Settings {
    pub ssid: String,
    pub wifi_pass: String,
    /// the radio's IPv4 address
    pub radio: String,
    /// the radio's network-remote user and password
    pub user: String,
    pub pass: String,
}

impl Settings {
    fn fields(&mut self) -> [&mut String; 5] {
        [&mut self.ssid, &mut self.wifi_pass, &mut self.radio, &mut self.user, &mut self.pass]
    }

    pub fn load(part: &EspNvsPartition<NvsDefault>) -> Self {
        let mut s = Self::default();
        let Ok(nvs) = EspNvs::new(part.clone(), NS, true) else { return s };
        let mut buf = [0u8; 128];
        for (k, f) in KEYS.iter().zip(s.fields()) {
            if let Ok(Some(v)) = nvs.get_str(k, &mut buf) {
                *f = v.to_string();
            }
        }
        s
    }

    pub fn save(&self, part: &EspNvsPartition<NvsDefault>) -> anyhow::Result<()> {
        let nvs = EspNvs::new(part.clone(), NS, true)?;
        let mut s = self.clone();
        for (k, f) in KEYS.iter().zip(s.fields()) {
            nvs.set_str(k, f)?;
        }
        Ok(())
    }

    /// Enough to try the radio.
    pub fn complete(&self) -> bool {
        !self.ssid.is_empty() && self.radio.parse::<std::net::Ipv4Addr>().is_ok() && !self.user.is_empty()
    }

    /// Take the fields of a submitted form (`application/x-www-form-urlencoded`); a password
    /// left empty keeps the one saved.
    pub fn update_from_form(&mut self, body: &str) {
        for pair in body.split('&') {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            let v = url_decode(v).trim().to_string();
            let k = url_decode(k);
            if let Some(i) = KEYS.iter().position(|x| *x == k) {
                let is_pass = k.ends_with("pass");
                if !(is_pass && v.is_empty()) {
                    *self.fields()[i] = v;
                }
            }
        }
    }
}

/// `+` is a space, `%XX` a byte.
pub fn url_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => {
                match core::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) {
                    Some(v) => {
                        out.push(v);
                        i += 2;
                    }
                    None => out.push(b'%'),
                }
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// For a value inside an HTML attribute.
pub fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;").replace('>', "&gt;")
}
