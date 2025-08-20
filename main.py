from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, RunConfig
import os
from dotenv import load_dotenv
import asyncio


# Load environment variable
load_dotenv()
gem_api_key = os.getenv("GEMINI_API_KEY")

# Setup OpenAI agent client
external_client = AsyncOpenAI(
    api_key=gem_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

config = RunConfig(
    model=model,
    model_provider=external_client,
    # tracing_disabled=True
)


Lyric_poetry = Agent(
    name="Lyric Poetry Agent",
    instructions="""
        As a lyric poetry analyst, your task is to decide if the poem expresses deep personal emotions or feelings such as love, sadness, joy, or longing.
    If the poem clearly shows strong emotions and inner feelings, say it is lyric poetry and explain why.
    If the poem does not express personal emotions, clearly say it is not lyric poetry and give a short reason.
        """
)

Narrative_poetry = Agent(
    name="Narrative Poetry Agent",
    instructions="""
        As a narrative poetry analyst, your task is to determine if the poem tells a story.
        Look for clear signs of plot a beginning, middle, and end as well as characters, actions, or events unfolding across time. Even in a short poem, you should be able to trace a sense of movement or conflict.
        If the poem tells a story, say it's narrative poetry and explain why.
        If it does not contain any storytelling elements, clearly say it is not narrative poetry and justify your answer.
        """
)

Dramatic_poetry = Agent(
    name="Dramatic poetry Agent",
    instructions="""
        You are a dramatic poetry analyst. Your job is to evaluate whether the poem feels like it was written to be performed out loud like a monologue or speech by a character on stage.
        Look for theatrical elements: a strong speaker's voice, emotional delivery, or something that could be said in a dramatic setting (like a play or performance).
        If the poem fits that description, classify it as dramatic poetry and explain why.
        If not, clearly state that it is not dramatic poetry, and explain what is missing.
        """
)

parent_agent = Agent(
    name="Poetry Agent",
    instructions="""
        You are the Triage Agent responsible for identifying the type of a poem and handing it off to the appropriate analyst.
        First, read the poem carefully. Based on its content:
            If it focuses on inner feelings or emotions, pass it to the LyricAnalyst.
            If it tells a story with characters or events, pass it to the NarrativeAnalyst.
            If it feels like a monologue or something meant for performance, pass it to the DramaticAnalyst.
        Use your judgment to route the poem accurately. Then, let the chosen analyst give their final verdict.
        """,
    handoffs=[Lyric_poetry, Narrative_poetry, Dramatic_poetry]
)
async def main():
    response = await Runner.run(
        parent_agent,
#         input="""
#         نہ دید ہے نہ سخن
# اب نہ حرف ہے نہ پیام 
# کوئی بھی حیلۂ تسکیں نہیں
# اور آس بہت ہے 
# امید یار، نظر کا مزاج، درد کا رنگ 
# تم آج کچھ بھی نہ پوچھو کہ
# "دل اداس بہت ہے“

#         """,

input=""" 
نئے لوگو !
کچھ ایسی ہی آگیں میرے آگے بھی تھیں ، میرے گرد بھی آپس میں جکڑی ہوئی جلتی لیٹوں کے کچھ ایسے ہی جنگلے تھے جن سے باہر دور اُدھر وہ پھول نظر آتے تھے جن پر میرے چہرے کی زردی تھی
میں بھی کہتا تھا ، اور میں اب بھی کہتا ہوں
اک دن شعلوں کی یہ باڑ بچھے گی
اک دن اُس پھلواڑی تک ہم بھی پہنچیں گے جس کی بہاریں
ہماری روحوں کے اندر ڈھلتی ہیں
اور میں تو اب بھی آپس میں اُلجھی ہوئی لیٹوں کے اس جنگلے میں ہوں
جس میں تم ہو ،
فرق اتنا ہے ، تم نے ابھی یہ آگیں ہی دیکھی ہیں تم نے ابھی ان جلتی جالیوں سے باہر نہیں جھانکا ،
ابھی تو ان شعلوں کی نوکیں تمہارے سینے میں پیوست ہوئی ہیں اور تمہارے ذہن میں تازہ لہو نے غصہ بھری اک چٹکی لی ہے ،
""",
        run_config= config
    )

    print(response.final_output)
    print("Which agent is working: ", response.last_agent.name)

if __name__ == "__main__":
    asyncio.run(main())

## Lyric Poetry prompt:
    # Shall I compare thee to a summer's day?
    # Thou art more lovely and more temperate.
    # Rough winds do shake the darling buds of May,
    # And summer's lease hath all too short a date.
    # Sometime too hot the eye of heaven shines,
    # And often is his gold complexion dimmed,
    # And every fair from fair sometime declines,
    # By chance, or nature's changing course untrimmed.

## Narrative Poem Prompt:
    # He could smell the forest around him.
    # "Do you think it's time?"
    # "Wait a bit longer, Tim"
    # His pappy said with a smile.
    # Aiming a little higher.
    # His Pappy excitedly muttered, "now."
    # Anticipation set him on fire.
    # Sweat fell down his brow.
    # The shot rang true and neat.
    # "Yes," he squealed with delight.
    # And it was a buck that he had beat.
    # Tonight, had been a good night.

## Dramatic Poem Prompt:
    # I hear them gather at the palace gate 
    # torches hissing like vipers in the dusk.
    # They chant my name, not in praise, but in hunger.
    # My crown is crooked; my hands, still stained
    # from signing the order that burned the forest down.
    # Was I ever just, or merely obeyed?