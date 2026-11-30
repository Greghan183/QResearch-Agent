import unittest
from types import SimpleNamespace
from chat import ChatSession
from llm_client import LLMClient, ModelError


class FakeModel:
    def __init__(self):
        self.messages = []
        self.fail = False
    def invoke(self, messages):
        self.messages = messages
        return SimpleNamespace(content='完整回答', response_metadata={'model_name':'mock'}, usage_metadata={})
    def stream(self, messages):
        self.messages = messages
        yield SimpleNamespace(content='量子')
        if self.fail:
            raise RuntimeError('模拟错误 secret')
        yield SimpleNamespace(content='计算')


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.client = LLMClient(config=SimpleNamespace(),model=self.model)
        self.chat = ChatSession(self.client,max_turns=2)
    def test_sync_and_followup(self):
        self.assertEqual(self.chat.ask('第一问'),'完整回答')
        self.chat.ask('第二问')
        self.assertEqual(len(self.model.messages),4)
        self.assertEqual(self.model.messages[1].content,'第一问')
    def test_stream(self):
        self.assertEqual(''.join(self.chat.ask_stream('问题')),'量子计算')
        self.assertEqual(self.chat.history[-1].content,'量子计算')
    def test_clear_and_limit(self):
        for q in ('一','二','三'):
            self.chat.ask(q)
        self.assertEqual(len(self.chat.history),4)
        self.chat.clear()
        self.chat.ask('新问题')
        self.assertEqual(len(self.model.messages),2)
    def test_failed_stream(self):
        self.chat.ask('已保存')
        self.model.fail=True
        with self.assertRaises(ModelError) as cm:
            list(self.chat.ask_stream('失败'))
        self.assertNotIn('secret', str(cm.exception))
        self.assertEqual(len(self.chat.history),2)
    def test_blank(self):
        with self.assertRaises(ValueError):
            self.chat.ask(' ')
        self.assertEqual(self.chat.history,[])
    def test_cancelled_stream(self):
        it=self.chat.ask_stream('取消')
        next(it)
        it.close()
        self.assertEqual(self.chat.history,[])


if __name__=='__main__':
    unittest.main()
