use std::collections::HashSet;
use std::sync::OnceLock;

use serde::Serialize;

pub const UNKNOWN_RARITY: &str = "Unknown";

pub const PLAIN: &[&str] = &[
    "C", "DNPR", "DNRPR", "DRPR", "KCC", "KCR", "MLR",
    "NPR", "NR", "R", "RPR", "SP", "SSP",
];

pub fn plain_sql() -> &'static str {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| {
        PLAIN
            .iter()
            .map(|c| format!("'{c}'"))
            .collect::<Vec<_>>()
            .join(", ")
    })
}
pub const PER_RARITY: usize = 2;

pub const RARITIES: &[(&str, &str, Option<&str>)] = &[
    ("C", "Common", Some("No foil anywhere: plain name, plain artwork")),
    ("KCC", "Kaiba corporation common", Some("Japanese only: a common with a hi-tech pattern and \"KC\" logo foil over the whole card")),
    ("SP", "Short print", Some("Looks like a common; it was just printed in smaller numbers")),
    ("SSP", "Super short print", Some("Looks like a common; printed in even smaller numbers than a short print")),
    ("R", "Rare", Some("Silver foil name, plain artwork")),
    ("KCR", "Kaiba corporation rare", Some("Japanese only: silver foil name, with a hi-tech pattern and \"KC\" logo foil over the whole card")),
    ("NR", "Normal rare", None),
    ("MLR", "Millennium rare", None),
    ("NPR", "Normal parallel rare", Some("A faint foil sheen over the whole card, plain name")),
    ("DNPR", "Duel terminal normal parallel rare", None),
    ("DNRPR", "Duel terminal normal rare parallel rare", None),
    ("RPR", "Rare parallel rare", None),
    ("DRPR", "Duel terminal rare parallel rare", None),
    ("MSR", "Mosaic rare", Some("Foil over the whole card in a pattern of tiny squares")),
    ("SFR", "Starfoil rare", Some("Foil over the whole card in a pattern of little stars")),
    ("ShR", "Shatterfoil rare", Some("Foil over the whole card in a shattered-glass pattern")),
    ("SR", "Super rare", Some("Shiny holo artwork, plain name")),
    ("MLSR", "Millennium super rare", None),
    ("SPR", "Super parallel rare", Some("Shiny holo artwork, with a faint parallel sheen over the whole card")),
    ("UR", "Ultra rare", Some("Gold foil name and shiny holo artwork")),
    ("MLUR", "Millennium ultra rare", None),
    ("UPR", "Ultra parallel rare", Some("Gold foil name and holo artwork, with a faint parallel sheen over the whole card")),
    ("PlR", "Platinum rare", Some("Silver name, silver foil frame edges and silver shine on the artwork")),
    ("GUR", "Gold rare", Some("Gold name, gold foil frame edges and gold shine on the artwork")),
    ("MLGR", "Millennium gold rare", None),
    ("PGR", "Premium gold rare", Some("Gold name and frame edges, glittery textured gold shine on the artwork")),
    ("ScR", "Secret rare", Some("Rainbow name, sparkly diagonal pattern on the artwork")),
    ("MLScR", "Millennium secret rare", None),
    ("GScR", "Gold secret rare", Some("Gold name, gold glitter on the artwork")),
    ("EScR", "Extra secret rare", Some("Rainbow name, secret rare artwork and a holo sheen across the whole card")),
    ("UScR", "Ultra secret rare", None),
    ("20ScR", "20th secret rare", None),
    ("PlScR", "Platinum secret rare", Some("Silver name, silver glitter on the artwork")),
    ("ScPR", "Secret parallel rare", None),
    ("EScPR", "Extra secret parallel rare", None),
    ("PScR", "Prismatic secret rare", Some("Rainbow name, a fine criss-cross prism pattern on the artwork")),
    ("UtR", "Ultimate rare", Some("Raised, textured artwork, frame and level stars; feel it with a finger")),
    ("CR", "Collector's rare", Some("Starlight-style rainbow streaks on the name and artwork only")),
    ("QCScR", "Quarter century secret rare", Some("\"25th\" watermark across the text box")),
    ("GR", "Ghost rare", Some("Pale, silvery 3D hologram in place of the artwork")),
    ("HGR", "Holographic rare", Some("Like a ghost rare, but the 3D hologram artwork is in full colour; mostly Japanese sets")),
    ("StR", "Starlight rare", Some("Rainbow foil streaks across the whole card, not only the artwork")),
    ("10000ScR", "10000 secret rare", Some("Only Ten Thousand Dragon: secret rare foil with a unique pattern")),
];

const ASH: &str = "Ash Blossom & Joyous Spring";
const BEWD: &str = "Blue-Eyes White Dragon";

pub const ONLINE: &[(&str, &str, &str)] = &[
    ("C", "AshBlossomJoyousSpring-L26D-EN-C-1E.png", ASH),
    ("R", "BlueEyesWhiteDragon-25YC-EN-R-LE.png", BEWD),
    ("SR", "AshBlossomJoyousSpring-RA01-EN-SR-1E.png", ASH),
    ("UR", "AshBlossomJoyousSpring-DUDE-EN-UR-1E.png", ASH),
    ("ScR", "AshBlossomJoyousSpring-MACR-EN-ScR-1E.png", ASH),
    ("UtR", "AshBlossomJoyousSpring-RA01-EN-UtR-1E.png", ASH),
    ("QCScR", "AshBlossomJoyousSpring-RA01-EN-QCScR-1E.png", ASH),
    ("GR", "BlueEyesWhiteDragon-GFP2-EN-GR-1E.png", BEWD),
    ("PlScR", "AshBlossomJoyousSpring-RA01-EN-PlScR-1E.png", ASH),
    ("CR", "AshBlossomJoyousSpring-RA01-EN-CR-1E.png", ASH),
    ("StR", "BlueEyesWhiteDragon-BLMM-EN-StR-1E.png", BEWD),
    ("PScR", "AshBlossomJoyousSpring-MP22-EN-PScR-1E.png", ASH),
    ("NR", "MaxxC-EXP4-KR-NR-1E.png", "Maxx \"C\""),
    ("SPR", "CyberDragon-20TH-JP-SPR.png", "Cyber Dragon"),
    ("UPR", "MysticalSpaceTyphoon-HL2-EN-UPR-UE.png", "Mystical Space Typhoon"),
    ("NPR", "CyberDragon-MF03-EN-NPR-LE.png", "Cyber Dragon"),
    ("GScR", "BlueEyesWhiteDragon-MVP1-EN-GScR-LE.png", BEWD),
    ("GUR", "BlueEyesWhiteDragon-MVP1-EN-GUR-1E.png", BEWD),
    ("EScR", "BlueEyesWhiteDragon-2020-EN-EScR-LE.png", BEWD),
    ("SP", "AshBlossomJoyousSpring-L26D-EN-C-1E.png", ASH),
    ("HGR", "AshBlossomJoyousSpring-RC04-JP-HGR.png", ASH),
    ("SSP", "AshBlossomJoyousSpring-L26D-EN-C-1E.png", ASH),
    ("KCC", "BlueEyesWhiteDragon-MVPI-JP-KCC.png", BEWD),
    ("KCR", "BlueEyesAlternativeWhiteDragon-MVPC-JP-KCR.png", "Blue-Eyes Alternative White Dragon"),
    ("PGR", "BlueEyesWhiteDragon-MAGO-EN-PGR-1E.png", BEWD),
    ("PlR", "MysticalSpaceTyphoon-NKRT-EN-PlR-LE.png", "Mystical Space Typhoon"),
    ("MSR", "CyberDragon-BP02-EN-MSR-1E.png", "Cyber Dragon"),
    ("SFR", "CyberDragon-BP01-EN-SFR-1E.png", "Cyber Dragon"),
    ("ShR", "Number44SkyPegasus-BP03-EN-SHR-1E.png", "Number 44: Sky Pegasus"),
    ("MLR", "DarkMagician-15AX-JP-MLR.png", "Dark Magician"),
    ("MLSR", "BlackSkullDragon-MP01-KR-MLSR-1E.png", "Black Skull Dragon"),
    ("MLUR", "DarkMagician-PGB1-JP-MLUR.png", "Dark Magician"),
    ("MLGR", "TheLegendaryExodiaIncarnate-MB01-KR-MLGR-1E.png", "The Legendary Exodia Incarnate"),
    ("UScR", "BladeKnight-CT1-EN-UScR-LE.png", "Blade Knight"),
    ("20ScR", "AshBlossomJoyousSpring-20TH-JP-20ScR.png", ASH),
    ("10000ScR", "TenThousandDragon-BLAR-EN-10000ScR-1E.png", "Ten Thousand Dragon"),
    ("ScPR", "DarkMagicianGirl-RDCA01-JP-ScPR.png", "Dark Magician Girl"),
    ("EScPR", "BlueEyesWhiteDragon-20AP-KR-EScPR-1E.png", BEWD),
    ("DNPR", "Kuriboh-DTP1-EN-DNPR-DT.png", "Kuriboh"),
    ("DRPR", "DarkMagician-DTP1-EN-DRPR-DT.png", "Dark Magician"),
];

#[derive(Debug, Clone, Serialize)]
pub struct RarityExample {
    pub image: String,
    pub name: String,
    pub number: Option<String>,
}

pub fn is_online_file(filename: &str) -> bool {
    ONLINE.iter().any(|(_, f, _)| *f == filename)
}

pub fn online_files() -> Vec<String> {
    let mut set: Vec<String> = ONLINE.iter().map(|(_, f, _)| (*f).to_string()).collect();
    set.sort();
    set.dedup();
    set
}

#[inline]
pub fn is_plain_code(code: &str) -> bool {
    PLAIN.contains(&code)
}

pub fn is_plain(codes: &[String]) -> bool {
    !codes.is_empty() && codes.iter().all(|c| is_plain_code(c))
}

pub fn rank(code: &str) -> usize {
    RARITIES
        .iter()
        .position(|(c, _, _)| *c == code)
        .unwrap_or(RARITIES.len())
}

pub fn by_rank(mut codes: Vec<String>) -> Vec<String> {
    codes.sort_by_key(|c| rank(c));
    codes
}

pub fn merged(mut codes: Vec<String>, more: &[String]) -> Vec<String> {
    for c in more {
        if !codes.contains(c) {
            codes.push(c.clone());
        }
    }
    codes
}

pub fn rarity_code(raw: &str) -> String {
    let s: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let key = s.to_ascii_lowercase();
    for &(code, name, _) in RARITIES {
        if code.to_ascii_lowercase() == key || name.to_ascii_lowercase() == key {
            return code.to_string();
        }
    }
    s
}

pub fn rarity_name(code: &str) -> String {
    if let Some((_, name, _)) = RARITIES.iter().find(|(c, _, _)| *c == code) {
        return (*name).to_string();
    }
    if code.contains(' ') {
        let mut chars = code.chars();
        if let Some(first) = chars.next() {
            return format!("{}{}", first, chars.as_str().to_lowercase());
        }
    }
    code.to_string()
}

pub fn rarity_hint(code: &str) -> Option<&'static str> {
    RARITIES
        .iter()
        .find(|(c, _, _)| *c == code)
        .and_then(|(_, _, hint)| *hint)
}

pub fn with_online(code: &str, mut examples: Vec<RarityExample>) -> Vec<RarityExample> {
    if examples.len() >= PER_RARITY {
        return examples;
    }
    if let Some((_, fname, name)) = ONLINE.iter().find(|(c, _, _)| *c == code) {
        if !examples.iter().any(|e| e.image == *fname) {
            examples.push(RarityExample {
                image: (*fname).to_string(),
                name: (*name).to_string(),
                number: None,
            });
        }
    }
    examples
}

pub fn unique_ordered(codes: &[String]) -> Vec<String> {
    let mut seen = HashSet::with_capacity(codes.len());
    let mut out = Vec::with_capacity(codes.len());
    for c in codes {
        if seen.insert(c.as_str()) {
            out.push(c.clone());
        }
    }
    out
}
