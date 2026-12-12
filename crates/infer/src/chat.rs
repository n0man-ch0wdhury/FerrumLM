//! Chat templates: how a conversation is written as one prompt for an instruction-tuned
//! model.
//!
//! A template wraps each message in the role markers the model was fine-tuned with and ends
//! with the header of the assistant's turn, so the model continues with its answer and ends
//! it with a stop token (`<|im_end|>`, `<|eot_id|>`) that the tokenizer already lists.

use ferrum_tokenizer::ByteLevelBpeTokenizer;

/// Who wrote a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Instructions for the whole conversation.
    System,
    /// The person.
    User,
    /// The model.
    Assistant,
}

impl Role {
    /// The role's name in the templates and in OpenAI's API (`system`, `user`, `assistant`).
    pub fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }

    /// Parses a role name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "system" => Some(Role::System),
            "user" => Some(Role::User),
            "assistant" => Some(Role::Assistant),
            _ => None,
        }
    }
}

/// One message of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// Author.
    pub role: Role,
    /// Text.
    pub content: String,
}

impl Message {
    /// A message from `role`.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into() }
    }
}

/// A prompt format for conversations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    /// `<|im_start|>role\ncontent<|im_end|>\n` (SmolLM2, Qwen2).
    ChatMl,
    /// `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>` (Llama 3). The
    /// `<|begin_of_text|>` that starts it is the tokenizer's BOS, added when encoding.
    Llama3,
}

impl ChatTemplate {
    /// Every template, for listing and lookup by [`Self::name`].
    pub const ALL: [ChatTemplate; 2] = [ChatTemplate::ChatMl, ChatTemplate::Llama3];

    /// Short name (`chatml`, `llama3`).
    pub fn name(self) -> &'static str {
        match self {
            ChatTemplate::ChatMl => "chatml",
            ChatTemplate::Llama3 => "llama3",
        }
    }

    /// The special tokens the template needs.
    fn markers(self) -> &'static [&'static str] {
        match self {
            ChatTemplate::ChatMl => &["<|im_start|>", "<|im_end|>"],
            ChatTemplate::Llama3 => &["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
        }
    }

    /// Whether `tok` has every special token the template needs.
    pub fn fits(self, tok: &ByteLevelBpeTokenizer) -> bool {
        self.markers().iter().all(|m| tok.special_id(m).is_some())
    }

    /// The template `tok` was made for, if it has one of their marker sets.
    pub fn detect(tok: &ByteLevelBpeTokenizer) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.fits(tok))
    }

    /// `messages` as one prompt, ending where the assistant's next answer begins.
    pub fn render(self, messages: &[Message]) -> String {
        let mut p = String::new();
        for m in messages {
            self.push_turn(&mut p, m.role.name(), Some(&m.content));
        }
        self.push_turn(&mut p, Role::Assistant.name(), None);
        p
    }

    /// Appends a turn by `role`: complete with `content`, or only its header.
    fn push_turn(self, p: &mut String, role: &str, content: Option<&str>) {
        match self {
            ChatTemplate::ChatMl => {
                p.push_str(&format!("<|im_start|>{role}\n"));
                if let Some(c) = content {
                    p.push_str(&format!("{c}<|im_end|>\n"));
                }
            }
            ChatTemplate::Llama3 => {
                p.push_str(&format!("<|start_header_id|>{role}<|end_header_id|>\n\n"));
                if let Some(c) = content {
                    p.push_str(&format!("{c}<|eot_id|>"));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates_render_multi_turn_conversations() {
        let conv = [
            Message::new(Role::System, "Be brief."),
            Message::new(Role::User, "Hi"),
            Message::new(Role::Assistant, "Hello!"),
            Message::new(Role::User, "2+2?"),
        ];
        assert_eq!(
            ChatTemplate::ChatMl.render(&conv),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            ChatTemplate::Llama3.render(&conv[1..2]),
            "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        for t in ChatTemplate::ALL {
            assert_eq!(ChatTemplate::ALL.iter().find(|x| x.name() == t.name()), Some(&t));
        }
        assert_eq!(Role::from_name("user"), Some(Role::User));
        assert_eq!(Role::from_name("tool"), None);
    }

    #[test]
    fn native_tokenizers_have_no_template() {
        assert_eq!(ChatTemplate::detect(&ByteLevelBpeTokenizer::new()), None);
    }
}
