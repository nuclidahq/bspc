//! Explicit physics provenance and structured diagnostics (no silent fallbacks).

use serde::{Deserialize, Serialize};

/// Severity of a physics or parsing diagnostic attached to a calculation result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiagnosticLevel {
    /// Informational provenance note.
    Info,
    /// Non-fatal physics approximation or ENSDF ambiguity warning.
    Warning,
}

/// A structured diagnostic entry describing a model choice or fallback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    /// Severity level.
    pub level: DiagnosticLevel,
    /// Machine-readable diagnostic code (e.g. `"SHAPE_XI_FALLBACK"`).
    pub code: String,
    /// Human-readable explanation.
    pub message: String,
}

/// Complete provenance record attached to every computed decay branch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicsProvenance {
    /// Nuclear charge distribution and radius source (e.g. `"2pF (Angeli-Marinova 2013)"`).
    pub nuclear_radius_source: String,
    /// Atomic potential model (e.g. `"DHFS + Latter tail"` or `"Relativistic DHF"`).
    pub atomic_potential_model: String,
    /// Atomic exchange model (e.g. `"Mougeot 2014"` or `"Löwdin Nitescu 2023"`).
    pub exchange_model: String,
    /// Shape factor model or experimental citation used.
    pub shape_factor_source: String,
    /// Ordered diagnostics and warnings emitted during calculation.
    pub diagnostics: Vec<Diagnostic>,
}

impl PhysicsProvenance {
    /// Create a new provenance record with empty diagnostics.
    pub fn new(
        nuclear_radius_source: impl Into<String>,
        atomic_potential_model: impl Into<String>,
        exchange_model: impl Into<String>,
        shape_factor_source: impl Into<String>,
    ) -> Self {
        Self {
            nuclear_radius_source: nuclear_radius_source.into(),
            atomic_potential_model: atomic_potential_model.into(),
            exchange_model: exchange_model.into(),
            shape_factor_source: shape_factor_source.into(),
            diagnostics: Vec::new(),
        }
    }

    /// Append a warning diagnostic to this provenance record.
    pub fn push_warning(&mut self, code: impl Into<String>, message: impl Into<String>) {
        self.diagnostics.push(Diagnostic {
            level: DiagnosticLevel::Warning,
            code: code.into(),
            message: message.into(),
        });
    }

    /// Append an informational diagnostic to this provenance record.
    pub fn push_info(&mut self, code: impl Into<String>, message: impl Into<String>) {
        self.diagnostics.push(Diagnostic {
            level: DiagnosticLevel::Info,
            code: code.into(),
            message: message.into(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provenance_records_diagnostics() {
        let mut prov = PhysicsProvenance::new(
            "2pF (Angeli-Marinova 2013)",
            "Relativistic DHF",
            "Löwdin Nitescu 2023",
            "Allowed C(W)=1",
        );
        prov.push_info("Q_SOURCE", "AME2020 Q_beta used");
        prov.push_warning("TENTATIVE_JP", "Parent J^pi is tentative in ENSDF");
        assert_eq!(prov.diagnostics.len(), 2);
        assert_eq!(prov.diagnostics[0].level, DiagnosticLevel::Info);
        assert_eq!(prov.diagnostics[1].level, DiagnosticLevel::Warning);
    }
}
