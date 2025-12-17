"""
Tests for ModelAdapters.
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, MagicMock
from optimized_prompting.model_adapters import (
    ModelAdapter,
    LlamaModelAdapter,
    OptModelAdapter,
    GPT2ModelAdapter,
    BertModelAdapter,
    DummyModelAdapter,
    create_model_adapter,
    ModelType,
)


class TestModelType:
    """Test ModelType enum."""

    def test_model_type_values(self):
        """Test that ModelType has expected values."""
        assert ModelType.LLAMA.value == "llama"
        assert ModelType.OPT.value == "opt"
        assert ModelType.GPT2.value == "gpt2"
        assert ModelType.BERT.value == "bert"
        assert ModelType.DUMMY.value == "dummy"

    def test_model_type_enum_values(self):
        """Test that ModelType enum works correctly."""
        # Test enum membership
        assert ModelType.LLAMA in ModelType
        assert ModelType.OPT in ModelType
        assert ModelType.GPT2 in ModelType
        assert ModelType.BERT in ModelType
        assert ModelType.DUMMY in ModelType

        # Test enum string representation
        assert str(ModelType.LLAMA.value) == "llama"
        assert str(ModelType.OPT.value) == "opt"


class TestLlamaModelAdapter:
    """Test LlamaModelAdapter."""

    def create_mock_llama_model(self):
        """Create a mock Llama model with expected structure."""
        model = Mock()
        model.model = Mock()
        model.model.layers = [Mock(spec=nn.Module) for _ in range(4)]
        model.model.embed_tokens = Mock(spec=nn.Module)
        model.model.embed_tokens.weight = torch.randn(1000, 768)
        model.lm_head = Mock(spec=nn.Module)
        return model

    def test_get_layers(self):
        """Test getting transformer layers."""
        model = self.create_mock_llama_model()
        adapter = LlamaModelAdapter(model)
        layers = adapter.get_layers()

        assert len(layers) == 4
        assert layers[0] is model.model.layers[0]

    def test_get_embedding_layer(self):
        """Test getting embedding layer."""
        model = self.create_mock_llama_model()
        adapter = LlamaModelAdapter(model)
        embed_layer = adapter.get_embedding_layer()

        assert embed_layer is model.model.embed_tokens

    def test_get_lm_head(self):
        """Test getting LM head."""
        model = self.create_mock_llama_model()
        adapter = LlamaModelAdapter(model)
        lm_head = adapter.get_lm_head()

        assert lm_head is model.lm_head

    def test_get_embedding_weight(self):
        """Test getting embedding weight matrix."""
        model = self.create_mock_llama_model()
        adapter = LlamaModelAdapter(model)
        embed_layer = adapter.get_embedding_layer()

        assert embed_layer.weight.shape == (1000, 768)
        assert torch.allclose(embed_layer.weight, model.model.embed_tokens.weight)

    def test_model_structure(self):
        """Test model structure access."""
        model = self.create_mock_llama_model()
        adapter = LlamaModelAdapter(model)

        # Check we can access all required components
        assert adapter.get_layers() is not None
        assert adapter.get_embedding_layer() is not None
        assert adapter.get_lm_head() is not None


class TestOptModelAdapter:
    """Test OptModelAdapter."""

    def create_mock_opt_model(self):
        """Create a mock OPT model with expected structure."""
        model = Mock()
        model.model = Mock()
        model.model.decoder = Mock()
        model.model.decoder.layers = [Mock(spec=nn.Module) for _ in range(6)]
        model.model.decoder.embed_tokens = Mock(spec=nn.Module)
        model.model.decoder.embed_tokens.weight = torch.randn(50000, 512)
        model.lm_head = Mock(spec=nn.Module)
        return model

    def test_get_layers(self):
        """Test getting transformer layers."""
        model = self.create_mock_opt_model()
        adapter = OptModelAdapter(model)
        layers = adapter.get_layers()

        assert len(layers) == 6
        assert layers[0] is model.model.decoder.layers[0]

    def test_get_embedding_layer(self):
        """Test getting embedding layer."""
        model = self.create_mock_opt_model()
        adapter = OptModelAdapter(model)
        embed_layer = adapter.get_embedding_layer()

        assert embed_layer is model.model.decoder.embed_tokens

    def test_get_lm_head(self):
        """Test getting LM head."""
        model = self.create_mock_opt_model()
        adapter = OptModelAdapter(model)
        lm_head = adapter.get_lm_head()

        assert lm_head is model.lm_head


class TestGPT2ModelAdapter:
    """Test GPT2ModelAdapter."""

    def create_mock_gpt2_model(self):
        """Create a mock GPT2 model with expected structure."""
        model = Mock()
        model.transformer = Mock()
        model.transformer.h = [Mock(spec=nn.Module) for _ in range(12)]
        model.transformer.wte = Mock(spec=nn.Module)
        model.transformer.wte.weight = torch.randn(50257, 768)
        model.lm_head = Mock(spec=nn.Module)
        return model

    def test_get_layers(self):
        """Test getting transformer layers."""
        model = self.create_mock_gpt2_model()
        adapter = GPT2ModelAdapter(model)
        layers = adapter.get_layers()

        assert len(layers) == 12
        assert layers[0] is model.transformer.h[0]

    def test_get_embedding_layer(self):
        """Test getting embedding layer."""
        model = self.create_mock_gpt2_model()
        adapter = GPT2ModelAdapter(model)
        embed_layer = adapter.get_embedding_layer()

        assert embed_layer is model.transformer.wte

    def test_get_lm_head(self):
        """Test getting LM head."""
        model = self.create_mock_gpt2_model()
        adapter = GPT2ModelAdapter(model)
        lm_head = adapter.get_lm_head()

        assert lm_head is model.lm_head


class TestBertModelAdapter:
    """Test BertModelAdapter."""

    def create_mock_bert_model(self):
        """Create a mock BERT model with expected structure."""
        model = Mock(spec=['bert'])  # Specify spec to limit attributes
        model.bert = Mock()
        model.bert.encoder = Mock()
        model.bert.encoder.layer = [Mock(spec=nn.Module) for _ in range(12)]
        model.bert.embeddings = Mock()
        model.bert.embeddings.word_embeddings = Mock(spec=nn.Module)
        model.bert.embeddings.word_embeddings.weight = torch.randn(30522, 768)
        # BERT doesn't have lm_head by default
        return model

    def test_get_layers(self):
        """Test getting transformer layers."""
        model = self.create_mock_bert_model()
        adapter = BertModelAdapter(model)
        layers = adapter.get_layers()

        assert len(layers) == 12
        assert layers[0] is model.bert.encoder.layer[0]

    def test_get_embedding_layer(self):
        """Test getting embedding layer."""
        model = self.create_mock_bert_model()
        adapter = BertModelAdapter(model)
        embed_layer = adapter.get_embedding_layer()

        assert embed_layer is model.bert.embeddings

    def test_get_lm_head(self):
        """Test getting LM head from BERT adapter."""
        model = self.create_mock_bert_model()

        # Test without cls
        adapter = BertModelAdapter(model)
        lm_head = adapter.get_lm_head()
        assert lm_head is None

        # Test with cls
        model_with_cls = self.create_mock_bert_model()
        model_with_cls.cls = Mock(spec=nn.Module)
        adapter = BertModelAdapter(model_with_cls)
        lm_head = adapter.get_lm_head()
        assert lm_head is model_with_cls.cls


class TestDummyModelAdapter:
    """Test DummyModelAdapter."""

    def test_initialization_with_params(self):
        """Test initialization with explicit parameters."""
        adapter = DummyModelAdapter(
            model=None,
            hidden_size=256,
            num_layers=4,
            vocab_size=1000
        )

        assert adapter._hidden_size == 256
        assert adapter._num_layers == 4
        assert adapter._vocab_size == 1000

    def test_initialization_with_defaults(self):
        """Test initialization with default parameters."""
        adapter = DummyModelAdapter(model=None)

        assert adapter._hidden_size == 128  # default value
        assert adapter._num_layers == 4  # default value
        assert adapter._vocab_size == 1000  # default value

    def test_get_layers(self):
        """Test getting dummy layers."""
        adapter = DummyModelAdapter(model=None, num_layers=3)
        layers = adapter.get_layers()

        # DummyModelAdapter returns empty list for layers
        assert len(layers) == 0
        assert isinstance(layers, list)

    def test_get_embedding_layer(self):
        """Test getting dummy embedding layer."""
        adapter = DummyModelAdapter(
            model=None,
            hidden_size=128,
            vocab_size=1000
        )
        embed_layer = adapter.get_embedding_layer()

        assert isinstance(embed_layer, nn.Module)
        assert hasattr(embed_layer, "weight")
        assert embed_layer.weight.shape == (1000, 128)

    def test_get_lm_head(self):
        """Test getting dummy LM head."""
        adapter = DummyModelAdapter(model=None)
        lm_head = adapter.get_lm_head()

        assert isinstance(lm_head, nn.Module)

    def test_get_embedding_weight(self):
        """Test getting embedding weights from dummy adapter."""
        adapter = DummyModelAdapter(
            model=None,
            hidden_size=256,
            vocab_size=2000
        )
        embed_layer = adapter.get_embedding_layer()

        assert embed_layer.weight.shape == (2000, 256)
        assert isinstance(embed_layer.weight, torch.nn.Parameter)


class TestCreateModelAdapter:
    """Test create_model_adapter factory function."""

    def test_create_llama_adapter(self):
        """Test creating Llama adapter."""
        model = Mock()
        model.model = Mock()
        model.model.layers = []
        model.model.embed_tokens = Mock()
        model.model.embed_tokens.weight = torch.randn(100, 32)

        adapter = create_model_adapter(ModelType.LLAMA, model)
        assert isinstance(adapter, LlamaModelAdapter)

    def test_create_opt_adapter(self):
        """Test creating OPT adapter."""
        model = Mock()
        model.model = Mock()
        model.model.decoder = Mock()
        model.model.decoder.layers = []
        model.model.decoder.embed_tokens = Mock()
        model.model.decoder.embed_tokens.weight = torch.randn(100, 32)

        adapter = create_model_adapter(ModelType.OPT, model)
        assert isinstance(adapter, OptModelAdapter)

    def test_create_gpt2_adapter(self):
        """Test creating GPT2 adapter."""
        model = Mock()
        model.transformer = Mock()
        model.transformer.h = []
        model.transformer.wte = Mock()
        model.transformer.wte.weight = torch.randn(100, 32)

        adapter = create_model_adapter(ModelType.GPT2, model)
        assert isinstance(adapter, GPT2ModelAdapter)

    def test_create_bert_adapter(self):
        """Test creating BERT adapter."""
        model = Mock()
        model.bert = Mock()
        model.bert.encoder = Mock()
        model.bert.encoder.layer = []
        model.bert.embeddings = Mock()
        model.bert.embeddings.word_embeddings = Mock()
        model.bert.embeddings.word_embeddings.weight = torch.randn(100, 32)

        adapter = create_model_adapter(ModelType.BERT, model)
        assert isinstance(adapter, BertModelAdapter)

    def test_create_dummy_adapter(self):
        """Test creating dummy adapter."""
        adapter = create_model_adapter(
            ModelType.DUMMY,
            None,
            hidden_size=512,
            num_layers=8,
            vocab_size=5000
        )
        assert isinstance(adapter, DummyModelAdapter)
        assert adapter._hidden_size == 512
        assert adapter._num_layers == 8
        assert adapter._vocab_size == 5000

    def test_create_unknown_adapter_raises_error(self):
        """Test that creating adapter with unknown type raises error."""
        with pytest.raises(KeyError):
            create_model_adapter("unknown_type", None)


class TestModelAdapterAbstractMethods:
    """Test that ModelAdapter is properly abstract."""

    def test_cannot_instantiate_base_adapter(self):
        """Test that ModelAdapter cannot be instantiated directly."""
        with pytest.raises(TypeError):
            ModelAdapter(Mock())

    def test_subclass_must_implement_abstract_methods(self):
        """Test that subclasses must implement all abstract methods."""

        class IncompleteAdapter(ModelAdapter):
            def get_layers(self):
                return []
            # Missing get_embedding_layer and get_lm_head

        # Should not be able to instantiate
        with pytest.raises(TypeError):
            IncompleteAdapter(Mock())